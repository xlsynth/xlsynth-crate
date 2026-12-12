// SPDX-License-Identifier: Apache-2.0

//! Compile a trusted DSLX module of scalar binary64 functions. The frontend
//! emits ordinary unoptimized XLS IR. The native backend inlines local calls
//! and recognizes a small set of standard library floating-point operations.
//! Unsupported instructions are errors.
//!
//! ```
//! use xlsynth_pir_compiler::expr::Program;
//! let program = Program::from_dslx("import float64 as f;
//!     pub fn square(x: f::F64) -> f::F64 { f::mul(x, x) }")?;
//! assert_eq!(program.function("square").unwrap().eval(&[3.0]), 9.0);
//! # Ok::<(), xlsynth_pir_compiler::CompilerError>(())
//! ```

use crate::apfloat::{binary, canonicalize_nan, finish, flush};
use crate::{CompilerError, JitCode, jit_builder};
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{Module, ModuleError};
use std::collections::HashMap;
use std::sync::Mutex;
use xlsynth_pir::ir::{self, NodePayload as N, NodeRef, Type};
use xlsynth_pir::ir_parser::Parser;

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
    /// Compile one DSLX module using the installed stdlib and bundled divider.
    pub fn from_dslx(source: &str) -> Result<Self, CompilerError> {
        Self::from_ir(&Self::dslx_to_ir(source)?)
    }

    /// Cache the unoptimized IR outside a latency-sensitive process.
    pub fn dslx_to_ir(source: &str) -> Result<String, CompilerError> {
        if source.len() > 256 * 1024 || source.contains('\0') {
            return Err(invalid("invalid DSLX module size or embedded NUL"));
        }
        let dir = tempfile::tempdir().map_err(|e| invalid(e.to_string()))?;
        std::fs::write(
            dir.path().join("f64_div.x"),
            include_str!("../dslx/f64_div.x"),
        )
        .map_err(|e| invalid(e.to_string()))?;
        let options = xlsynth::DslxConvertOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        xlsynth::convert_dslx_to_ir_text(source, std::path::Path::new("formula.x"), &options)
            .map(|text| text.ir)
            .map_err(|e| invalid(e.to_string()))
    }

    /// Compile a cache from the same toolchain. The names of imported
    /// routines are reserved and must refer to the matching standard library.
    pub fn from_ir(source: &str) -> Result<Self, CompilerError> {
        if source.len() > 2 * 1024 * 1024 {
            return Err(invalid("IR exceeds 2 MiB"));
        }
        let package = Parser::new(source)
            .parse_xls_package()
            .map_err(|e| invalid(e.to_string()))?;
        xlsynth_pir::ir_verify::verify_package(&package).map_err(|e| invalid(e.to_string()))?;
        let prefix = format!("__{}__", package.name);
        let mut functions = Vec::new();
        for member in &package.members {
            let ir::PackageMember::Function(f) = member else {
                return Err(invalid("unexpected block"));
            };
            if let Some(name) = f.name.strip_prefix(&prefix) {
                if !is_double(&f.ret_ty)
                    || !f.param_nodes().all(|p| is_double(&p.ty))
                    || f.params.len() > 64
                {
                    return Err(invalid(format!("expected scalar F64 signature for {name}")));
                }
                functions.push((name, f));
            }
        }
        if !(1..=256).contains(&functions.len()) {
            return Err(invalid("expected 1 to 256 functions"));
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

        for (index, &(name, f)) in functions.iter().enumerate() {
            if names.insert(name.to_owned(), index).is_some() {
                return Err(invalid("duplicate function"));
            }
            let id = module.declare_anonymous_function(&sig).map_err(backend)?;
            ids.push(id);
            ctx.func.signature = sig.clone();
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut frontend);
            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);
            let base = builder.block_params(block)[0];

            let args = (0..f.params.len())
                .map(|i| {
                    Scalar::Double(builder.ins().load(
                        types::F64,
                        MemFlags::trusted(),
                        base,
                        (i * 8) as i32,
                    ))
                })
                .collect::<Vec<_>>();
            let Scalar::Double(result) = lower(&mut builder, &package, f, &args, &mut 4096, 0)?
            else {
                return Err(invalid("expected F64 result"));
            };
            builder.ins().return_(&[result]);
            builder.finalize();
            module.define_function(id, &mut ctx).map_err(backend)?;
            module.clear_context(&mut ctx);
        }
        module.finalize_definitions().map_err(backend)?;
        let entries = ids
            .into_iter()
            .zip(functions)
            .map(|(id, (_, f))| {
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
                    arity: f.params.len(),
                }
            })
            .collect();
        Ok(Self {
            _code: Mutex::new(code),
            names,
            entries,
        })
    }

    /// Index for repeated argument-checked calls.
    pub fn function_index(&self, name: &str) -> Option<usize> {
        self.names.get(name).copied()
    }

    /// Resolve an expression by its declared name.
    pub fn function(&self, name: &str) -> Option<Function<'_>> {
        self.function_at(*self.names.get(name)?)
    }

    /// Resolve an expression by its compiled index.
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

fn invalid(message: impl Into<String>) -> CompilerError {
    CompilerError::InvalidArgument(message.into())
}

fn is_double(ty: &Type) -> bool {
    matches!(ty, Type::Tuple(fields) if fields.iter().map(Box::as_ref).eq([&Type::Bits(1), &Type::Bits(11), &Type::Bits(52)]))
}

// DSLX threads a token and an activation predicate through some standard
// functions. The supported operations are pure, so the token has no runtime
// representation. Keep the payload's type separate from the native C ABI.
#[derive(Clone, Copy)]
enum Scalar {
    Double(Value),
    Single(Value),
    Bit(Value),
    Bits64(u64),
    Token,
    WithToken(Value),
}

fn lower(
    b: &mut FunctionBuilder<'_>,
    pkg: &ir::Package,
    f: &ir::Fn,
    args: &[Scalar],
    remaining: &mut usize,
    depth: usize,
) -> Result<Scalar, CompilerError> {
    use Scalar::*;
    if depth > 32 || f.nodes.len() > *remaining || f.params.len() != args.len() {
        return Err(invalid(format!(
            "invalid arity or expansion limit at {}",
            f.name
        )));
    }
    *remaining -= f.nodes.len();
    let mut values = vec![None; f.nodes.len()];
    for (param, arg) in f.params.iter().zip(args) {
        values[param.index] = Some(*arg);
    }
    for (i, node) in f.nodes.iter().enumerate() {
        let get = |n: &NodeRef| {
            values
                .get(n.index)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("undefined operand"))
        };
        let bad = || {
            invalid(format!(
                "unsupported node in {} at id {}",
                f.name, node.text_id
            ))
        };
        let value = match &node.payload {
            N::Nil | N::Param => continue,
            N::AfterAll(_) => Token,
            N::Literal(lit) if node.ty == Type::Bits(64) => {
                Bits64(lit.to_u64().map_err(|_| bad())?)
            }
            N::Literal(lit) if is_double(&node.ty) => {
                let field = |i| {
                    lit.get_element(i)
                        .and_then(|v| v.to_u64())
                        .map_err(|_| bad())
                };
                let bits = field(0)? << 63 | field(1)? << 52 | field(2)?;
                Double(b.ins().f64const(f64::from_bits(bits)))
            }
            N::Literal(lit) if node.ty == Type::Bits(1) => Bit(b
                .ins()
                .iconst(types::I8, lit.to_u64().map_err(|_| bad())? as i64)),
            N::Tuple(fields) if fields.len() == 2 => match (get(&fields[0])?, get(&fields[1])?) {
                (Token, Double(x) | Single(x)) => WithToken(x),
                _ => return Err(bad()),
            },
            N::TupleIndex { tuple, index } => match (get(tuple)?, index) {
                (WithToken(_), 0) => Token,
                (WithToken(x), 1) if b.func.dfg.value_type(x) == types::F32 => Single(x),
                (WithToken(x), 1) => Double(x),
                _ => return Err(bad()),
            },
            N::Sel {
                selector,
                cases,
                default: None,
            } if cases.len() == 2 => match (get(selector)?, get(&cases[0])?, get(&cases[1])?) {
                (Bit(test), Double(no), Double(yes)) => Double(b.ins().select(test, yes, no)),
                _ => return Err(bad()),
            },
            N::Unop(ir::Unop::Not, x) => {
                let Bit(x) = get(x)? else { return Err(bad()) };
                Bit(b.ins().bxor_imm(x, 1))
            }
            N::Nary(ir::NaryOp::And, xs) if xs.len() == 2 => {
                let (Bit(x), Bit(y)) = (get(&xs[0])?, get(&xs[1])?) else {
                    return Err(bad());
                };
                Bit(b.ins().band(x, y))
            }
            N::Invoke { to_apply, operands } => {
                let args = operands.iter().map(get).collect::<Result<Vec<_>, _>>()?;
                let name = to_apply.as_str();
                if name.starts_with(&format!("__{}__", pkg.name))
                    || name.starts_with(&format!("__itok__{}__", pkg.name))
                {
                    lower(
                        b,
                        pkg,
                        pkg.get_fn(name).ok_or_else(bad)?,
                        &args,
                        remaining,
                        depth + 1,
                    )?
                } else {
                    if name == "__itok__apfloat__downcast__11_52_8_23"
                        && !operands.last().is_some_and(|r| {
                            matches!(&f.nodes[r.index].payload, N::Literal(v) if v.bits_equals_u64_value(0))
                        }) {
                        return Err(invalid("downcast requires nearest-even rounding"));
                    }
                    intrinsic(b, name, &args)?
                }
            }
            _ => return Err(bad()),
        };
        values[i] = Some(value);
    }
    f.ret_node_ref
        .and_then(|n| values[n.index])
        .ok_or_else(|| invalid("missing result"))
}

fn intrinsic(
    b: &mut FunctionBuilder<'_>,
    name: &str,
    args: &[Scalar],
) -> Result<Scalar, CompilerError> {
    use Scalar::*;
    Ok(match (name, args) {
        ("__float64__unflatten", &[Bits64(bits)]) => Double(b.ins().f64const(f64::from_bits(bits))),
        ("__float64__add__0", &[Double(x), Double(y)]) => Double(binary(b, "add", x, y)),
        ("__float64__sub__0", &[Double(x), Double(y)]) => Double(binary(b, "sub", x, y)),
        ("__float64__mul", &[Double(x), Double(y)]) => Double(binary(b, "mul", x, y)),
        ("__f64_div__div", &[Double(x), Double(y)]) => {
            let q = b.ins().fdiv(x, y);
            Double(canonicalize_nan(b, q))
        }
        ("__apfloat__abs__11_52", &[Double(x)]) => Double(b.ins().fabs(x)),
        ("__float64__negate", &[Double(x)]) => Double(b.ins().fneg(x)),
        ("__float64__ceil_with_denorms", &[Double(x)]) => {
            let result = b.ins().ceil(x);
            Double(canonicalize_nan(b, result))
        }
        ("__float64__floor_with_denorms", &[Double(x)]) => {
            let result = b.ins().floor(x);
            Double(canonicalize_nan(b, result))
        }
        ("__itok__float64__round__0", &[Token, Bit(_), Double(x)]) => {
            let result = b.ins().nearest(x);
            WithToken(canonicalize_nan(b, result))
        }
        ("__itok__float64__round__1", &[Token, Bit(_), Double(x)]) => {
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
            let result = b.ins().fcopysign(rounded, x);
            WithToken(canonicalize_nan(b, result))
        }
        ("__itok__float64__fma", &[Token, Bit(_), Double(x), Double(y), Double(z)]) => {
            let (x, y, z) = (flush(b, x), flush(b, y), flush(b, z));
            let r = b.ins().fma(x, y, z);
            WithToken(finish(b, r))
        }
        ("__itok__apfloat__downcast__11_52_8_23", &[Token, Bit(_), Double(x), Bit(_)]) => {
            let single = b.ins().fdemote(types::F32, x);
            WithToken(canonicalize_nan(b, single))
        }
        ("__apfloat__upcast_with_denorms__8_23_11_52", &[Single(x)]) => {
            Double(b.ins().fpromote(types::F64, x))
        }
        (_, &[Double(x), Double(y)]) => {
            let cc = match name {
                "__float64__lt_2" => FloatCC::LessThan,
                "__float64__lte_2" => FloatCC::LessThanOrEqual,
                "__float64__gt_2" => FloatCC::GreaterThan,
                "__float64__gte_2" => FloatCC::GreaterThanOrEqual,
                "__float64__eq_2" => FloatCC::Equal,
                _ => return Err(invalid(format!("unsupported invocation {name}"))),
            };
            let (x, y) = (flush(b, x), flush(b, y));
            Bit(b.ins().fcmp(cc, x, y))
        }
        _ => {
            return Err(invalid(format!(
                "unsupported invocation or signature {name}"
            )));
        }
    })
}
