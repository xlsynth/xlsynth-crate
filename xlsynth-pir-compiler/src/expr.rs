// SPDX-License-Identifier: Apache-2.0

//! Straight-line scalar expressions compiled by the native PIR backend.
//!
//! Each body consists of zero or more `let name = expression;` bindings
//! followed by the result expression. Inputs and arithmetic are binary64.
//! The operators are unary `-`, then `* /`, then `+ -`, then comparisons
//! (`== != < <= > >=`) in decreasing precedence. Comparisons produce 0 or 1.
//! Built-ins are `select(test, yes, no)` (zero is false),
//! `abs`, `min`, `max`, `floor`, `ceil`, `round` (ties away from zero),
//! `even` (ties to even), `f32` (narrow then widen), and `fma`.
//!
//! Use [`compile`] for one expression with a known arity. Use [`Program`]
//! to compile a batch of named expressions into one allocation.
//!
//! ```
//! use xlsynth_pir_compiler::expr::Program;
//! let program = Program::compile(&[("norm2", &["x", "y"], "x*x + y*y")])?;
//! let norm2 = program.function("norm2").unwrap();
//! assert_eq!(norm2.eval(&[3.0, 4.0]), 25.0);
//! # Ok::<(), xlsynth_pir_compiler::CompilerError>(())
//! ```

use crate::{CompilerError, JitCode, jit_builder};
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{Module, ModuleError};
use std::collections::HashMap;
use std::sync::Mutex;

/// Compile a scalar expression into a callable that owns its machine code.
/// The number of arguments is checked at compile time by Rust.
///
/// ```
/// use xlsynth_pir_compiler::expr;
/// let linear = expr::compile(["slope", "x", "offset"], "slope*x + offset")?;
/// assert_eq!(linear([2., 3., 1.]), 7.);
/// # Ok::<(), xlsynth_pir_compiler::CompilerError>(())
/// ```
pub fn compile<const N: usize>(
    parameters: [&str; N],
    body: &str,
) -> Result<impl Fn([f64; N]) -> f64 + Send + Sync + use<N>, CompilerError> {
    let program = Program::compile(&[("expression", &parameters, body)])?;
    Ok(move |args: [f64; N]| program.function_at(0).unwrap().eval(&args))
}

/// Finalized native expressions sharing one executable allocation.
pub struct Program {
    // JITModule is Send but has unsynchronized compiler state. No invocation
    // accesses that state or takes a lock.
    _code: Mutex<JitCode>,
    names: HashMap<String, usize>,
    entries: Vec<Entry>,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Program")
            .field("functions", &self.entries.len())
            .finish()
    }
}

/// One private native entrypoint. Its code belongs to the enclosing program.
#[derive(Debug)]
struct Entry {
    invoke: unsafe extern "C" fn(*const f64) -> f64,
    arity: usize,
}

/// A resolved expression that can be called without a symbol lookup.
#[derive(Clone, Copy, Debug)]
pub struct Function<'a>(&'a Entry);

impl Program {
    /// Compile `(name, parameter names, source)` triples in declaration order.
    /// Function names are unique. Each expression has its own scope.
    /// The returned program owns the code and can be shared between threads.
    ///
    /// At most 256 expressions and 256 KiB of source are accepted per batch.
    /// Each expression is limited to 64 parameters, 64 KiB of ASCII source,
    /// 4096 subexpressions and 64 levels of nesting.
    pub fn compile(functions: &[(&str, &[&str], &str)]) -> Result<Self, CompilerError> {
        if functions.len() > 256 {
            return Err(CompilerError::InvalidArgument(
                "too many expressions".into(),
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
        let mut total_bytes = 0;
        for (index, &(name, params, source)) in functions.iter().enumerate() {
            if name.is_empty() || name.len() > 256 || !name.is_ascii() {
                return Err(CompilerError::InvalidArgument(
                    "invalid expression name".into(),
                ));
            }
            let invalid =
                |why: &str| CompilerError::InvalidArgument(format!("expression '{name}': {why}"));
            if names.insert(name.to_owned(), index).is_some() {
                return Err(invalid("duplicate name"));
            }
            if params.len() > 64 || source.len() > 65536 || !source.is_ascii() {
                return Err(invalid(
                    "expected at most 64 parameters and 64 KiB of ASCII source",
                ));
            }
            total_bytes += source.len();
            if total_bytes > 256 * 1024 {
                return Err(invalid("program exceeds 256 KiB"));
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
            for (i, &param) in params.iter().enumerate() {
                if param.is_empty()
                    || param.len() > 256
                    || param == "let"
                    || identifier(param) != param
                {
                    return Err(invalid("invalid parameter name"));
                }
                let value =
                    builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), base, (i * 8) as i32);
                if vars.insert(param, value).is_some() {
                    return Err(invalid("duplicate parameter"));
                }
            }
            let mut parser = Parser {
                builder: &mut builder,
                vars,
                rest: source.trim_start(),
                remaining: 4096,
            };
            let result = parser.body().map_err(|why| {
                invalid(&format!(
                    "{why} at byte {}",
                    source.len() - parser.rest.len()
                ))
            })?;
            builder.ins().return_(&[result]);
            builder.finalize();
            module.define_function(id, &mut ctx).map_err(backend)?;
            module.clear_context(&mut ctx);
        }
        module.finalize_definitions().map_err(backend)?;
        let entries = ids
            .into_iter()
            .zip(functions)
            .map(|(id, (_, params, _))| {
                let address = module.get_finalized_function(id);
                // SAFETY: every function has the C signature defined above.
                // Only Function::eval invokes it, while holding a borrow of the
                // program.
                let invoke = unsafe {
                    std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64) -> f64>(
                        address,
                    )
                };
                Entry {
                    invoke,
                    arity: params.len(),
                }
            })
            .collect();
        Ok(Self {
            _code: Mutex::new(code),
            names,
            entries,
        })
    }

    /// Resolve an expression by its declared name.
    pub fn function(&self, name: &str) -> Option<Function<'_>> {
        self.function_at(*self.names.get(name)?)
    }

    /// Resolve an expression by its position in the input to `compile`.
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

/// Lower expressions directly to one block of SSA, bounding both parser
/// recursion and total expression size before optimization.
struct Parser<'s, 'b, 'f> {
    builder: &'b mut FunctionBuilder<'f>,
    vars: HashMap<&'s str, Value>,
    rest: &'s str,
    remaining: usize,
}

fn identifier(text: &str) -> &str {
    let end = text
        .bytes()
        .enumerate()
        .take_while(|&(i, c)| c.is_ascii_alphabetic() || c == b'_' || (i > 0 && c.is_ascii_digit()))
        .count();
    &text[..end]
}

impl<'s> Parser<'s, '_, '_> {
    fn body(&mut self) -> Result<Value, String> {
        while identifier(self.rest) == "let" {
            self.take("let");
            let name = self.name()?;
            if !self.take("=") {
                return Err("expected '='".into());
            }
            let value = self.expression(0, 0)?;
            if self.vars.insert(name, value).is_some() {
                return Err(format!("duplicate binding '{name}'"));
            }
            if !self.take(";") {
                return Err("expected ';'".into());
            }
        }
        let result = self.expression(0, 0)?;
        if !self.rest.is_empty() {
            return Err("unexpected trailing input".into());
        }
        Ok(result)
    }

    fn take(&mut self, pattern: &str) -> bool {
        if let Some(rest) = self.rest.strip_prefix(pattern) {
            self.rest = rest.trim_start();
            true
        } else {
            false
        }
    }

    fn name(&mut self) -> Result<&'s str, String> {
        let name = identifier(self.rest);
        if name.is_empty() || name == "let" || name.len() > 256 {
            return Err("expected identifier".into());
        }
        self.take(name);
        Ok(name)
    }

    fn expression(&mut self, min: u8, depth: u8) -> Result<Value, String> {
        if depth >= 64 || self.remaining == 0 {
            return Err("expression too deeply nested or too large".into());
        }
        self.remaining -= 1;
        let mut lhs = self.atom(depth + 1)?;
        while let Some((op, precedence)) = [
            ("==", 1),
            ("!=", 1),
            ("<=", 1),
            (">=", 1),
            ("<", 1),
            (">", 1),
            ("+", 2),
            ("-", 2),
            ("*", 3),
            ("/", 3),
        ]
        .into_iter()
        .find(|(op, _)| self.rest.starts_with(op))
        {
            if precedence < min {
                break;
            }
            self.take(op);
            let rhs = self.expression(precedence + 1, depth + 1)?;
            lhs = match op {
                "+" => self.builder.ins().fadd(lhs, rhs),
                "-" => self.builder.ins().fsub(lhs, rhs),
                "*" => self.builder.ins().fmul(lhs, rhs),
                "/" => self.builder.ins().fdiv(lhs, rhs),
                _ => {
                    let cc = match op {
                        "==" => FloatCC::Equal,
                        "!=" => FloatCC::NotEqual,
                        "<" => FloatCC::LessThan,
                        "<=" => FloatCC::LessThanOrEqual,
                        ">" => FloatCC::GreaterThan,
                        ">=" => FloatCC::GreaterThanOrEqual,
                        _ => unreachable!(),
                    };
                    let flag = self.builder.ins().fcmp(cc, lhs, rhs);
                    let yes = self.builder.ins().f64const(1.0);
                    let no = self.builder.ins().f64const(0.0);
                    self.builder.ins().select(flag, yes, no)
                }
            };
        }
        Ok(lhs)
    }

    fn atom(&mut self, depth: u8) -> Result<Value, String> {
        if self.take("-") {
            let x = self.expression(4, depth)?;
            return Ok(self.builder.ins().fneg(x));
        }
        if self.take("(") {
            let x = self.expression(0, depth)?;
            if !self.take(")") {
                return Err("expected ')'".into());
            }
            return Ok(x);
        }
        if self
            .rest
            .starts_with(|c: char| c.is_ascii_digit() || c == '.')
        {
            let mut tail = self
                .rest
                .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
            if let Some(exp) = tail.strip_prefix(['E', 'e']) {
                tail = exp
                    .strip_prefix(['+', '-'])
                    .unwrap_or(exp)
                    .trim_start_matches(|c: char| c.is_ascii_digit());
            }
            let value = self.rest[..self.rest.len() - tail.len()]
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or("invalid numeric literal")?;
            self.rest = tail.trim_start();
            return Ok(self.builder.ins().f64const(value));
        }
        let name = self.name()?;
        if !self.take("(") {
            return self
                .vars
                .get(name)
                .copied()
                .ok_or_else(|| format!("unknown variable '{name}'"));
        }
        let mut args = Vec::with_capacity(3);
        loop {
            args.push(self.expression(0, depth)?);
            if self.take(")") {
                break;
            }
            if args.len() == 3 || !self.take(",") {
                return Err("expected ')' or ','".into());
            }
        }
        let b = &mut self.builder;
        Ok(match (name, args.as_slice()) {
            ("abs", &[x]) => b.ins().fabs(x),
            ("floor", &[x]) => b.ins().floor(x),
            ("ceil", &[x]) => b.ins().ceil(x),
            ("even", &[x]) => b.ins().nearest(x),
            ("round", &[x]) => {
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
            ("f32", &[x]) => {
                let single = b.ins().fdemote(types::F32, x);
                b.ins().fpromote(types::F64, single)
            }
            ("min", &[x, y]) => b.ins().fmin(x, y),
            ("max", &[x, y]) => b.ins().fmax(x, y),
            ("fma", &[x, y, z]) => b.ins().fma(x, y, z),
            ("select", &[cond, x, y]) => {
                let zero = b.ins().f64const(0.0);
                let test = b.ins().fcmp(FloatCC::NotEqual, cond, zero);
                b.ins().select(test, x, y)
            }
            _ => {
                return Err(format!(
                    "unknown function or wrong argument count for '{name}'"
                ));
            }
        })
    }
}
