// SPDX-License-Identifier: Apache-2.0

use crate::ast::Expr as VExpr;
use crate::ast_spanned::SpannedExpr;
use crate::value::Value4;
use std::collections::BTreeMap;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PortDir {
    Input,
    Output,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PortTy {
    Wire,
    Logic,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortDecl {
    pub dir: PortDir,
    pub ty: PortTy,
    pub signed: bool,
    pub width: u32,
    pub packed_dims: Vec<u32>,
    pub unpacked_dims: Vec<u32>,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedModule {
    pub name: String,
    pub params: BTreeMap<String, Value4>,
    pub ports: Vec<PortDecl>,
    pub header_span: Span,
    pub endmodule_span: Span,
    pub items: Vec<ModuleItem>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionDecl {
    pub name: String,
    pub ret_width: u32,
    pub ret_signed: bool,
    pub args: Vec<Decl>,
    pub locals: Vec<Decl>,
    pub body: FunctionBody,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FunctionBody {
    UniqueCasez {
        casez_span: Span,
        selector: VExpr,
        selector_span: Span,
        endcase_span: Span,
        arms: Vec<CasezArm>,
    },
    Assign {
        value: VExpr,
        value_spanned: SpannedExpr,
        value_span: Span,
    },
    Procedure {
        assigns: Vec<FunctionAssign>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionAssign {
    pub lhs: String,
    pub value: VExpr,
    pub value_span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CasezPattern {
    pub width: u32,
    /// Verbatim bits string (MSB-first), may include '?'.
    pub bits_msb: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CasezArm {
    pub pat: Option<CasezPattern>, // None => default
    pub pat_span: Option<Span>,
    pub arm_span: Span,
    pub value: VExpr,
    pub value_span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decl {
    pub name: String,
    pub signed: bool,
    pub width: u32,
    pub packed_dims: Vec<u32>,
    pub unpacked_dims: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlwaysFf {
    pub clk_name: String,
    pub body: Stmt,
}

/// An explicit named port connection, expressed in the enclosing module's
/// scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortConnection {
    pub expr: VExpr,
    pub spanned: SpannedExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModuleItem {
    Instance {
        module: String,
        name: String,
        connections: BTreeMap<String, PortConnection>,
        span: Span,
    },
    Decl {
        decl: Decl,
        span: Span,
    },
    Assign {
        lhs: Lhs,
        rhs: VExpr,
        rhs_spanned: SpannedExpr,
        rhs_span: Span,
        span: Span,
    },
    Function {
        func: FunctionDecl,
        span: Span,
        body_span: Span,
        begin_span: Option<Span>,
        end_span: Option<Span>,
    },
    AlwaysFf {
        always_ff: AlwaysFf,
        span: Span,
    },
    GenerateFor {
        genvar: String,
        start: VExpr,
        limit: VExpr,
        body: Vec<ModuleItem>,
        span: Span,
    },
    GenerateIf {
        branches: Vec<GenerateBranch>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateBranch {
    pub cond: Option<VExpr>,
    pub body: Vec<ModuleItem>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    Begin(Vec<Stmt>),
    If {
        cond: VExpr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
    },
    NbaAssign {
        lhs: Lhs,
        rhs: VExpr,
    },
    Display {
        fmt: String,
        args: Vec<VExpr>,
    },
    Empty,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lhs {
    Ident(String),
    Index {
        base: String,
        index: VExpr,
    },
    PackedIndex {
        base: String,
        indices: Vec<VExpr>,
    },
    Slice {
        base: String,
        /// Constant selectors preceding the final part-select, e.g.
        /// `a[1][3:2]`.
        indices: Vec<u32>,
        msb: VExpr,
        lsb: VExpr,
    },
    /// A statically invalid selection still provides a context for the RHS.
    OutOfBounds {
        base: String,
        width: Option<u32>,
    },
}

impl Lhs {
    /// The signal named on the left-hand side, even for an invalid select.
    pub(crate) fn base(&self) -> &str {
        match self {
            Self::Ident(base)
            | Self::Index { base, .. }
            | Self::PackedIndex { base, .. }
            | Self::Slice { base, .. }
            | Self::OutOfBounds { base, .. } => base,
        }
    }

    /// A statically out-of-bounds write evaluates its RHS but drives no signal.
    pub(crate) fn driven_base(&self) -> Option<&str> {
        match self {
            Self::OutOfBounds { .. } => None,
            _ => Some(self.base()),
        }
    }

    /// Expressions read to select the destination of a partial write.
    pub(crate) fn selectors(&self) -> impl Iterator<Item = &VExpr> {
        let (indices, last): (&[VExpr], _) = match self {
            Self::Ident(_) | Self::OutOfBounds { .. } => (&[], None),
            Self::Index { index, .. } => (std::slice::from_ref(index), None),
            Self::PackedIndex { indices, .. } => (indices, None),
            Self::Slice { msb, lsb, .. } => (std::slice::from_ref(msb), Some(lsb)),
        };
        indices.iter().chain(last)
    }
}
