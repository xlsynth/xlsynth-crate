// SPDX-License-Identifier: Apache-2.0

//! Elaborate the selected instance tree into one signal namespace. Typed port
//! assignments let the ordinary scheduler order individual signals across
//! module boundaries, including feedback through independent outputs.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::Expr;
use crate::ast_spanned::{SpannedExpr, SpannedExprKind};
use crate::generate_constructs::elaborate_pipeline_items;
use crate::sv_ast::{
    Decl, FunctionBody, FunctionDecl, Lhs, ModuleItem, ParsedModule, PortConnection, PortDir, Stmt,
};
use crate::{Error, Result};

/// One active instance. Keep the descent stack off the Rust call stack and
/// check recursion only along this path, so siblings can reuse a definition.
struct Frame<'a> {
    module: &'a str,
    path: String,
    items: std::vec::IntoIter<ModuleItem>,
    bindings: BTreeMap<String, Binding>,
    instances: BTreeSet<String>,
}

impl<'a> Frame<'a> {
    fn new(src: &str, module: &'a ParsedModule, path: String) -> Result<Self> {
        let items = elaborate_pipeline_items(src, &module.params, &module.items)?;
        let bindings = parent_bindings(module, &items);
        Ok(Self {
            module: &module.name,
            path,
            items: items.into_iter(),
            bindings,
            instances: BTreeSet::new(),
        })
    }
}

/// Expand only reachable definitions, preserving source spans and lexical
/// bindings. The top keeps its public interface and all child ports become
/// typed internal signals.
pub(crate) fn elaborate_top(
    src: &str,
    name: &str,
    modules: &BTreeMap<String, ParsedModule>,
) -> Result<ParsedModule> {
    let root = modules
        .get(name)
        .ok_or_else(|| Error::Parse(format!("unknown top module `{name}`")))?;
    let mut top = ParsedModule {
        name: root.name.clone(),
        params: root.params.clone(),
        ports: root.ports.clone(),
        header_span: root.header_span,
        endmodule_span: root.endmodule_span,
        items: Vec::new(),
    };
    let mut stack = vec![Frame::new(src, root, String::new())?];
    let mut active = BTreeSet::from([root.name.as_str()]);
    while let Some(frame) = stack.last_mut() {
        let Some(mut item) = frame.items.next() else {
            active.remove(frame.module);
            stack.pop();
            continue;
        };
        let parent = InstanceScope::new(&frame.path);
        let ModuleItem::Instance {
            module,
            name,
            mut connections,
            ..
        } = item
        else {
            if !frame.path.is_empty() {
                parent.qualify_item(&mut item);
            }
            top.items.push(item);
            continue;
        };
        let path = parent.qualified(&name);
        if frame.bindings.contains_key(&name) || !frame.instances.insert(name) {
            return Err(Error::Parse(format!("duplicate instance `{path}`")));
        }
        let child = modules.get(&module).ok_or_else(|| {
            Error::Parse(format!(
                "unknown child module `{module}` in instance `{path}`"
            ))
        })?;
        if !active.insert(&child.name) {
            return Err(Error::Parse(format!(
                "recursive instantiation of module `{module}` at `{path}`"
            )));
        }
        let scope = InstanceScope::new(&path);
        for port in &child.ports {
            let formal = scope.qualified(&port.name);
            let connection = connections
                .remove(&port.name)
                .ok_or_else(|| Error::Parse(format!("missing port connection `{formal}`")))?;
            top.items.push(ModuleItem::Decl {
                decl: Decl {
                    name: formal.clone(),
                    width: port.width,
                    signed: port.signed,
                    packed_dims: port.packed_dims.clone(),
                    unpacked_dims: port.unpacked_dims.clone(),
                },
                span: connection.spanned.span,
            });
            top.items.push(connect_port(
                port.dir,
                formal,
                connection,
                &frame.bindings,
                &parent,
            )?);
        }
        if let Some(port) = connections.keys().next() {
            return Err(Error::Parse(format!(
                "unknown port `{port}` on instance `{path}` of `{module}`"
            )));
        }
        for (param, value) in &child.params {
            top.params.insert(scope.qualified(param), value.clone());
        }
        stack.push(Frame::new(src, child, path)?);
    }
    Ok(top)
}

/// Names visible to a port connection in the enclosing module.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Binding {
    ReadOnly,
    Writable,
    Function,
}

/// Indexes declarations before binding instances, regardless of source order.
fn parent_bindings(top: &ParsedModule, items: &[ModuleItem]) -> BTreeMap<String, Binding> {
    let mut bindings: BTreeMap<_, _> = top
        .params
        .keys()
        .map(|p| (p.clone(), Binding::ReadOnly))
        .collect();
    for port in &top.ports {
        let binding = match port.dir {
            PortDir::Input => Binding::ReadOnly,
            PortDir::Output => Binding::Writable,
        };
        bindings.insert(port.name.clone(), binding);
    }
    for item in items {
        match item {
            ModuleItem::Decl { decl, .. } => bindings.insert(decl.name.clone(), Binding::Writable),
            ModuleItem::Function { func, .. } => {
                bindings.insert(func.name.clone(), Binding::Function)
            }
            _ => continue, // Only declarations introduce names for connection expressions.
        };
    }
    bindings
}

/// Models the port boundary as an assignment with the destination's declared
/// type.
fn connect_port(
    dir: PortDir,
    formal: String,
    connection: PortConnection,
    bindings: &BTreeMap<String, Binding>,
    parent: &InstanceScope,
) -> Result<ModuleItem> {
    let PortConnection {
        mut expr,
        mut spanned,
    } = connection;
    let span = spanned.span;
    let (lhs, rhs, rhs_spanned) = match dir {
        PortDir::Input => {
            let mut reads = BTreeSet::new();
            let mut calls = BTreeSet::new();
            expr.collect_refs(&mut reads, &mut calls);
            for name in reads {
                if !matches!(
                    bindings.get(&name),
                    Some(Binding::ReadOnly | Binding::Writable)
                ) {
                    return Err(Error::Parse(format!(
                        "input `{formal}` references unknown signal or parameter `{name}`"
                    )));
                }
            }
            for name in calls {
                if bindings.get(&name) != Some(&Binding::Function) {
                    return Err(Error::Parse(format!(
                        "input `{formal}` calls unknown function `{name}`"
                    )));
                }
            }
            parent.qualify_expr(&mut expr);
            parent.qualify_spanned(&mut spanned);
            (Lhs::Ident(formal), expr, spanned)
        }
        PortDir::Output => {
            let Expr::Ident(actual) = expr else {
                return Err(Error::Parse(format!(
                    "output `{formal}` must connect to a signal name"
                )));
            };
            if bindings.get(&actual) != Some(&Binding::Writable) {
                return Err(Error::Parse(format!(
                    "output `{formal}` requires a declared writable signal, got `{actual}`"
                )));
            }
            (
                Lhs::Ident(parent.qualified(&actual)),
                Expr::Ident(formal.clone()),
                SpannedExpr {
                    span,
                    kind: SpannedExprKind::Ident(formal),
                },
            )
        }
    };
    Ok(ModuleItem::Assign {
        lhs,
        rhs,
        rhs_spanned,
        rhs_span: span,
        span,
    })
}

/// Qualifies module names by instance path while preserving a helper's lexical
/// bindings.
struct InstanceScope<'a> {
    instance: &'a str,
    locals: BTreeSet<String>,
}

impl<'a> InstanceScope<'a> {
    fn new(instance: &'a str) -> Self {
        Self {
            instance,
            locals: BTreeSet::new(),
        }
    }

    fn qualified(&self, name: &str) -> String {
        if self.instance.is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.instance)
        }
    }

    /// Keep the spanned coverage AST in lockstep with the simulation AST.
    fn qualify_item(&self, item: &mut ModuleItem) {
        match item {
            ModuleItem::Decl { decl, .. } => decl.name = self.qualified(&decl.name),
            ModuleItem::Assign {
                lhs,
                rhs,
                rhs_spanned,
                ..
            } => {
                self.qualify_lhs(lhs);
                self.qualify_expr(rhs);
                self.qualify_spanned(rhs_spanned);
            }
            ModuleItem::Function { func, .. } => self.qualify_function(func),
            ModuleItem::AlwaysFf { always_ff, .. } => {
                self.qualify_ident(&mut always_ff.clk_name);
                self.qualify_stmt(&mut always_ff.body);
            }
            ModuleItem::Instance { .. }
            | ModuleItem::GenerateIf { .. }
            | ModuleItem::GenerateFor { .. } => {
                unreachable!("instances and generate items are handled separately");
            }
        }
    }

    /// Qualify both the target and every expression evaluated at the edge.
    fn qualify_stmt(&self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Begin(stmts) => {
                for stmt in stmts {
                    self.qualify_stmt(stmt);
                }
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.qualify_expr(cond);
                self.qualify_stmt(then_branch);
                if let Some(other) = else_branch {
                    self.qualify_stmt(other);
                }
            }
            Stmt::NbaAssign { lhs, rhs } => {
                self.qualify_lhs(lhs);
                self.qualify_expr(rhs);
            }
            Stmt::Display { args, .. } => {
                for arg in args {
                    self.qualify_expr(arg);
                }
            }
            Stmt::Empty => { /* No names to bind. */ }
        }
    }

    fn qualify_ident(&self, name: &mut String) {
        if !self.locals.contains(name) {
            *name = self.qualified(name);
        }
    }

    fn qualify_call(&self, name: &mut String) {
        if !name.starts_with('$') {
            *name = self.qualified(name);
        }
    }

    fn qualify_expr(&self, expr: &mut Expr) {
        expr.visit_mut(&mut |node| match node {
            Expr::Ident(name) => self.qualify_ident(name),
            Expr::Call { name, .. } => self.qualify_call(name),
            _ => { /* Only names change during elaboration. */ }
        });
    }

    fn qualify_spanned(&self, expr: &mut SpannedExpr) {
        expr.visit_mut(&mut |node| match &mut node.kind {
            SpannedExprKind::Ident(name) => self.qualify_ident(name),
            SpannedExprKind::Call { name, .. } => self.qualify_call(name),
            _ => { /* Preserve the original expression and source span. */ }
        });
    }

    fn qualify_lhs(&self, lhs: &mut Lhs) {
        let base = match lhs {
            Lhs::Ident(base) | Lhs::OutOfBounds { base, .. } => base,
            Lhs::Index { base, index } => {
                self.qualify_expr(index);
                base
            }
            Lhs::PackedIndex { base, indices } => {
                for index in indices {
                    self.qualify_expr(index);
                }
                base
            }
            Lhs::Slice { base, msb, lsb, .. } => {
                self.qualify_expr(msb);
                self.qualify_expr(lsb);
                base
            }
        };
        *base = self.qualified(base);
    }

    /// Binds helper calls and free variables to this instance, including the
    /// return variable.
    fn qualify_function(&self, func: &mut FunctionDecl) {
        let body_scope = InstanceScope {
            instance: self.instance,
            locals: func
                .args
                .iter()
                .chain(&func.locals)
                .map(|d| d.name.clone())
                .collect(),
        };
        func.name = self.qualified(&func.name);
        match &mut func.body {
            FunctionBody::Assign {
                value,
                value_spanned,
                ..
            } => {
                body_scope.qualify_expr(value);
                body_scope.qualify_spanned(value_spanned);
            }
            FunctionBody::Procedure { assigns } => {
                for assign in assigns {
                    body_scope.qualify_ident(&mut assign.lhs);
                    body_scope.qualify_expr(&mut assign.value);
                }
            }
            FunctionBody::UniqueCasez { selector, arms, .. } => {
                body_scope.qualify_expr(selector);
                for arm in arms {
                    body_scope.qualify_expr(&mut arm.value);
                }
            }
        }
    }
}
