// SPDX-License-Identifier: Apache-2.0

//! Execute pre-edge display blocks in source order and expose individual
//! display actions for inspection.

use crate::Error;
use crate::LogicBit;
use crate::Result;
use crate::Signedness;
use crate::Value4;
use crate::ast::BinaryOp;
use crate::ast::Expr as VExpr;
use crate::ast::UnaryOp;
use crate::combo_eval::{EvalScope, FunctionCoverage};
use crate::eval::eval_ast;
use crate::sv_ast::Stmt;

/// One conditional display in the elaborated signal namespace.
#[derive(Debug, Clone)]
pub struct SimObserver {
    /// Local clock signal qualified by instance, before clock alias resolution.
    pub clk_name: String,
    pub cond: VExpr,
    pub fmt: String,
    pub args: Vec<VExpr>,
}

pub fn extract_observers(clk_name: &str, stmt: &Stmt) -> Result<Vec<SimObserver>> {
    let mut out: Vec<SimObserver> = Vec::new();
    collect(stmt, None, clk_name, &mut out)?;
    Ok(out)
}

fn collect(
    stmt: &Stmt,
    cur_cond: Option<VExpr>,
    clk_name: &str,
    out: &mut Vec<SimObserver>,
) -> Result<()> {
    match stmt {
        Stmt::Begin(stmts) => {
            for s in stmts {
                collect(s, cur_cond.clone(), clk_name, out)?;
            }
            Ok(())
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let then_cond = and_opt(cur_cond.clone(), cond.clone());
            collect(then_branch, then_cond, clk_name, out)?;

            if let Some(e) = else_branch {
                let else_cond = and_opt(cur_cond, else_taken_cond(cond.clone()));
                collect(e, else_cond, clk_name, out)?;
            }
            Ok(())
        }
        Stmt::Display { fmt, args } => {
            let cond = cur_cond.unwrap_or_else(true_expr);
            out.push(SimObserver {
                clk_name: clk_name.to_string(),
                cond,
                fmt: fmt.clone(),
                args: args.clone(),
            });
            Ok(())
        }
        Stmt::NbaAssign { .. } => Err(Error::Parse(
            "cannot extract observer from stateful assignment".to_string(),
        )),
        Stmt::Empty => Ok(()),
    }
}

fn and_opt(a: Option<VExpr>, b: VExpr) -> Option<VExpr> {
    match a {
        None => Some(b),
        Some(a) => Some(VExpr::Binary {
            op: BinaryOp::LogicalAnd,
            lhs: Box::new(a),
            rhs: Box::new(b),
        }),
    }
}

fn true_expr() -> VExpr {
    VExpr::Literal(Value4::new(1, Signedness::Unsigned, vec![LogicBit::One]))
}

/// A procedural else runs whenever the condition has no known one bit.
fn else_taken_cond(cond: VExpr) -> VExpr {
    VExpr::Binary {
        op: BinaryOp::CaseNeq,
        lhs: Box::new(VExpr::Unary {
            op: UnaryOp::ReduceOr,
            expr: Box::new(cond),
        }),
        rhs: Box::new(true_expr()),
    }
}

fn instance_path(clk_name: &str) -> Option<&str> {
    clk_name.rsplit_once('.').map(|(instance, _)| instance)
}

/// Walk the original control flow so displays share their guard's evaluation
/// and only selected branches contribute helper calls.
pub(crate) fn for_each_display(
    m: &crate::pipeline_compile::CompiledPipelineModule,
    scope: EvalScope<'_>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
    mut emit: impl FnMut(Option<&str>, String),
) -> Result<()> {
    let mut pending = Vec::new();
    for block in &m.observer_blocks {
        let path = instance_path(&block.clk_name);
        pending.push(&block.body);
        while let Some(stmt) = pending.pop() {
            match stmt {
                Stmt::Begin(stmts) => pending.extend(stmts.iter().rev()),
                Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                } => {
                    let value = scope.eval(cond, None, coverage.as_deref_mut())?;
                    if value.to_bool4() == LogicBit::One {
                        pending.push(then_branch);
                    } else if let Some(other) = else_branch {
                        pending.push(other);
                    }
                }
                Stmt::Display { fmt, args } => {
                    let values = args
                        .iter()
                        .map(|arg| scope.eval(arg, None, coverage.as_deref_mut()))
                        .collect::<Result<Vec<_>>>()?;
                    emit(path, format_display(fmt, &values));
                }
                Stmt::Empty => { /* No display or condition to evaluate. */ }
                Stmt::NbaAssign { .. } => {
                    unreachable!("pipeline compilation rejects mixed assignments and displays")
                }
            }
        }
    }
    Ok(())
}

impl SimObserver {
    /// The originating instance, or None for displays in the top module.
    pub fn instance_path(&self) -> Option<&str> {
        instance_path(&self.clk_name)
    }

    /// Evaluate one isolated action using only the supplied signal values.
    pub fn eval_and_format(&self, env: &crate::Env) -> Result<Option<String>> {
        let c = eval_ast(&self.cond, env, None)?;
        if c.to_bool4() != LogicBit::One {
            return Ok(None);
        }
        let mut avs: Vec<Value4> = Vec::with_capacity(self.args.len());
        for a in &self.args {
            avs.push(eval_ast(a, env, None)?);
        }
        Ok(Some(format_display(&self.fmt, &avs)))
    }
}

fn format_display(fmt: &str, args: &[Value4]) -> String {
    // Minimal formatter: replace `%d` / `%0d` with decimal text (or X if
    // unknown).
    let mut out = String::new();
    let mut i = 0usize;
    let mut arg_i = 0usize;
    let bs = fmt.as_bytes();
    while i < bs.len() {
        if bs[i] == b'%' {
            let mut j = i + 1;
            if j < bs.len() && bs[j] == b'0' {
                j += 1;
            }
            if j < bs.len() && bs[j] == b'd' {
                let v = args.get(arg_i);
                arg_i += 1;
                if let Some(v) = v {
                    if let Some(s) = v.to_decimal_string_if_known() {
                        out.push_str(&s);
                    } else {
                        out.push('X');
                    }
                } else {
                    out.push('X');
                }
                i = j + 1;
                continue;
            }
        }
        out.push(bs[i] as char);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{EvalScope, for_each_display, format_display};
    use crate::Env;
    use crate::LogicBit;
    use crate::Signedness;
    use crate::Value4;
    use crate::compile_pipeline_module_with_top;

    fn vbits(width: u32, signedness: Signedness, msb: &str) -> Value4 {
        assert_eq!(msb.len(), width as usize);
        let mut bits = Vec::with_capacity(width as usize);
        for c in msb.chars().rev() {
            bits.push(match c {
                '0' => LogicBit::Zero,
                '1' => LogicBit::One,
                'x' | 'X' => LogicBit::X,
                'z' | 'Z' => LogicBit::Z,
                _ => panic!("bad bit char {c}"),
            });
        }
        Value4::new(width, signedness, bits)
    }

    #[test]
    fn format_display_supports_percent_0d() {
        let out = format_display(
            "a=%0d b=%d",
            &[
                vbits(4, Signedness::Unsigned, "0011"),
                vbits(4, Signedness::Unsigned, "0101"),
            ],
        );
        assert_eq!(out, "a=3 b=5");
    }

    #[test]
    fn child_displays_preserve_order_and_take_else_on_unknown_vector() {
        let rtl = r#"module top(input wire clk);
  watch u(.tick(clk));
endmodule
module watch(input wire tick);
  always_ff @(posedge tick) begin
    if (2'bx0) $display("unexpected");
    else begin
      $display("first");
      $display("second");
    end
  end
endmodule
"#;
        let module = compile_pipeline_module_with_top(rtl, "top").unwrap();
        let env = Env::new();
        let scope = EvalScope::module(&env, &module.combo.functions);
        let mut lines = Vec::new();
        for_each_display(&module, scope, None, |path, line| {
            assert_eq!(path, Some("u"));
            lines.push(line);
        })
        .unwrap();
        assert_eq!(lines, ["first", "second"]);
        let inspected: Vec<_> = module
            .observers
            .iter()
            .filter_map(|obs| obs.eval_and_format(&env).unwrap())
            .collect();
        assert_eq!(inspected, lines);
    }
}
