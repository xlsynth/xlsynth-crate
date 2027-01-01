// SPDX-License-Identifier: Apache-2.0

//! Shared signal declarations, assignments and sequential regions after
//! elaboration and packed selection lowering.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::Error;
use crate::LogicBit;
use crate::Result;
use crate::Signedness;
use crate::Value4;
use crate::ast::Expr;
use crate::ast_spanned::SpannedExpr;
use crate::packed::rewrite_packed_expr;
use crate::packed::rewrite_packed_lhs;
use crate::packed::rewrite_packed_spanned_expr;
use crate::sv_ast::Decl;
use crate::sv_ast::FunctionBody;
use crate::sv_ast::FunctionDecl;
use crate::sv_ast::Lhs;
use crate::sv_ast::ModuleItem;
use crate::sv_ast::PortDecl;
use crate::sv_ast::PortDir as SvPortDir;
use crate::sv_ast::Span;
use crate::sv_ast::Stmt;

/// Committed register values keyed by paths relative to the selected top.
/// For example, `left.stage.q` names register `q` in instance `left.stage`.
pub type State = BTreeMap<String, Value4>;

#[derive(Debug, Clone)]
pub struct DeclInfo {
    pub width: u32,
    pub signedness: Signedness,
    pub packed_dims: Vec<u32>,
    pub unpacked_dims: Vec<u32>,
}

/// Resolves the shape of a selection's base in its lexical scope.
pub(crate) trait DeclLookup {
    fn get(&self, name: &str) -> Option<&DeclInfo>;
}

impl DeclLookup for BTreeMap<String, DeclInfo> {
    fn get(&self, name: &str) -> Option<&DeclInfo> {
        BTreeMap::get(self, name)
    }
}

/// Function arguments need their full dimensions only while lowering the body.
/// Borrow the compiled locals and module declarations for the other lookups.
struct FunctionDecls<'a> {
    locals: &'a BTreeMap<String, DeclInfo>,
    args: BTreeMap<&'a str, DeclInfo>,
    module: &'a BTreeMap<String, DeclInfo>,
}

impl DeclLookup for FunctionDecls<'_> {
    fn get(&self, name: &str) -> Option<&DeclInfo> {
        self.locals
            .get(name)
            .or_else(|| self.args.get(name))
            .or_else(|| self.module.get(name))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortDir {
    Input,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Port {
    pub dir: PortDir,
    pub name: String,
    pub width: u32,
}

#[derive(Debug, Clone)]
pub struct ModuleAssign {
    pub lhs: Lhs,
    pub rhs: Expr,
    pub rhs_span: Span,
    pub rhs_spanned: Option<SpannedExpr>,
}

impl ModuleAssign {
    pub fn lhs_base(&self) -> &str {
        self.lhs.base()
    }
}

/// A case item with its literal sized at compile time. None marks the default.
#[derive(Debug, Clone)]
pub struct CasezArm {
    pub pat: Option<Value4>,
    pub value: Expr,
}

#[derive(Debug, Clone)]
pub struct FunctionVar {
    pub name: String,
    pub width: u32,
    pub signedness: Signedness,
}

#[derive(Debug, Clone)]
pub struct FunctionAssign {
    pub lhs: String,
    pub expr: Expr,
}

#[derive(Debug, Clone)]
pub struct CompiledFunction {
    pub name: String,
    pub ret_width: u32,
    pub ret_signedness: Signedness,
    pub args: Vec<FunctionVar>,
    pub locals: BTreeMap<String, DeclInfo>,
    pub body: CompiledFunctionBody,
}

#[derive(Debug, Clone)]
pub enum CompiledFunctionBody {
    Casez {
        selector: Expr,
        pattern_width: u32,
        arms: Vec<CasezArm>,
    },
    Expr {
        expr: Expr,
        expr_spanned: Option<SpannedExpr>,
    },
    Procedure {
        assigns: Vec<FunctionAssign>,
    },
}

/// Compiled data-path representation shared by combo and pipeline flows.
#[derive(Debug, Clone)]
pub struct CompiledModule {
    pub module_name: String,
    pub consts: BTreeMap<String, Value4>,
    pub input_ports: Vec<Port>,
    pub output_ports: Vec<Port>,
    pub decls: BTreeMap<String, DeclInfo>,
    pub assigns: Vec<ModuleAssign>,
    pub functions: BTreeMap<String, CompiledFunction>,
}

/// Compiled sequential region (typically one merged `always_ff` block group).
#[derive(Debug, Clone)]
pub struct CompiledSeqBlock {
    pub module_name: String,
    pub clk_name: String,
    pub consts: BTreeMap<String, Value4>,
    pub decls: BTreeMap<String, DeclInfo>,
    pub state_regs: BTreeSet<String>,
    pub body: Stmt,
}

impl CompiledSeqBlock {
    pub fn initial_state_x(&self) -> State {
        let mut s: State = BTreeMap::new();
        for name in &self.state_regs {
            let info = self.decls.get(name).expect("decl checked");
            s.insert(
                name.clone(),
                Value4::new(
                    info.width,
                    info.signedness,
                    vec![LogicBit::X; info.width as usize],
                ),
            );
        }
        s
    }

    /// Step a standalone region. Module functions belong to the pipeline
    /// and require [`crate::step_pipeline_state_with_env`].
    pub fn step(&self, inputs: &crate::Env, state: &State) -> Result<State> {
        crate::module_eval::step_module(self, inputs, state)
    }
}

/// Lowers module header ports into runtime port vectors and declaration info.
pub(crate) fn lower_ports(
    ports: &[PortDecl],
) -> (Vec<Port>, Vec<Port>, BTreeMap<String, DeclInfo>) {
    let mut input_ports: Vec<Port> = Vec::new();
    let mut output_ports: Vec<Port> = Vec::new();
    let mut decls: BTreeMap<String, DeclInfo> = BTreeMap::new();

    for p in ports {
        let dir = match p.dir {
            SvPortDir::Input => PortDir::Input,
            SvPortDir::Output => PortDir::Output,
        };
        let port = Port {
            dir: dir.clone(),
            name: p.name.clone(),
            width: p.width,
        };
        match dir {
            PortDir::Input => input_ports.push(port),
            PortDir::Output => output_ports.push(port),
        }
        decls.insert(p.name.clone(), decl_info_from_port_decl(p));
    }

    (input_ports, output_ports, decls)
}

/// Adds `logic` declarations from module items into `decls`.
pub(crate) fn extend_decls_from_items(
    items: &[ModuleItem],
    decls: &mut BTreeMap<String, DeclInfo>,
    reject_duplicates: bool,
) -> Result<()> {
    for it in items {
        if let ModuleItem::Decl { decl: d, .. } = it {
            if reject_duplicates && decls.contains_key(&d.name) {
                return Err(Error::Parse(format!("duplicate decl `{}`", d.name)));
            }
            decls.insert(d.name.clone(), decl_info_from_decl(d));
        }
    }
    Ok(())
}

/// Lowers an assign item using packed rewrites and span-preserving parsed AST.
pub(crate) fn lower_assign(
    lhs: &Lhs,
    rhs: &Expr,
    rhs_spanned: &SpannedExpr,
    rhs_span: Span,
    decls: &BTreeMap<String, DeclInfo>,
    preserve_spans: bool,
) -> Result<ModuleAssign> {
    let lhs = rewrite_packed_lhs(lhs.clone(), decls)?;
    let rhs = rewrite_packed_expr(rhs.clone(), decls)?;
    let rhs_spanned = if preserve_spans {
        Some(rewrite_packed_spanned_expr(rhs_spanned.clone(), decls)?)
    } else {
        None
    };
    Ok(ModuleAssign {
        lhs,
        rhs,
        rhs_span,
        rhs_spanned,
    })
}

/// Lowers a function declaration into compiled function form.
pub(crate) fn lower_function(
    f: &FunctionDecl,
    decls: &BTreeMap<String, DeclInfo>,
    preserve_spans: bool,
) -> Result<CompiledFunction> {
    let args: Vec<FunctionVar> = f.args.iter().map(lower_decl_to_function_var).collect();
    let locals: BTreeMap<String, DeclInfo> = f
        .locals
        .iter()
        .map(|d| (d.name.clone(), decl_info_from_decl(d)))
        .collect();
    let fn_decls = FunctionDecls {
        locals: &locals,
        args: f
            .args
            .iter()
            .map(|d| (d.name.as_str(), decl_info_from_decl(d)))
            .collect(),
        module: decls,
    };

    let body = match &f.body {
        FunctionBody::UniqueCasez { selector, arms, .. } => {
            let selector = rewrite_packed_expr(selector.clone(), &fn_decls)?;
            let mut out_arms: Vec<CasezArm> = Vec::new();
            let mut pattern_width = 0;
            for a in arms {
                let value = rewrite_packed_expr(a.value.clone(), &fn_decls)?;
                let pat = if let Some(p) = &a.pat {
                    pattern_width = pattern_width.max(p.width);
                    Some(crate::parser::parse_casez_literal(p.width, &p.bits_msb)?)
                } else {
                    None
                };
                out_arms.push(CasezArm { pat, value });
            }
            CompiledFunctionBody::Casez {
                selector,
                pattern_width,
                arms: out_arms,
            }
        }
        FunctionBody::Assign {
            value,
            value_spanned,
            ..
        } => {
            let expr = rewrite_packed_expr(value.clone(), &fn_decls)?;
            let expr_spanned = if preserve_spans {
                Some(rewrite_packed_spanned_expr(
                    value_spanned.clone(),
                    &fn_decls,
                )?)
            } else {
                None
            };
            CompiledFunctionBody::Expr { expr, expr_spanned }
        }
        FunctionBody::Procedure { assigns } => {
            let mut out_assigns: Vec<FunctionAssign> = Vec::with_capacity(assigns.len());
            for a in assigns {
                let expr = rewrite_packed_expr(a.value.clone(), &fn_decls)?;
                out_assigns.push(FunctionAssign {
                    lhs: a.lhs.clone(),
                    expr,
                });
            }
            CompiledFunctionBody::Procedure {
                assigns: out_assigns,
            }
        }
    };

    Ok(CompiledFunction {
        name: f.name.clone(),
        ret_width: f.ret_width,
        ret_signedness: if f.ret_signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
        args,
        locals,
        body,
    })
}

fn decl_info_from_decl(d: &Decl) -> DeclInfo {
    DeclInfo {
        width: d.width,
        signedness: if d.signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
        packed_dims: d.packed_dims.clone(),
        unpacked_dims: d.unpacked_dims.clone(),
    }
}

fn decl_info_from_port_decl(p: &PortDecl) -> DeclInfo {
    DeclInfo {
        width: p.width,
        signedness: if p.signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
        packed_dims: p.packed_dims.clone(),
        unpacked_dims: p.unpacked_dims.clone(),
    }
}

fn lower_decl_to_function_var(d: &Decl) -> FunctionVar {
    FunctionVar {
        name: d.name.clone(),
        width: d.width,
        signedness: if d.signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
    }
}
