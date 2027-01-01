// SPDX-License-Identifier: Apache-2.0

//! Lower an elaborated design into continuous assignments and clocked bodies.
//! All event controls must trace back to a single rising-edge clock.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::Error;
use crate::LogicBit;
use crate::Result;
use crate::Value4;
use crate::ast::Expr;
use crate::compiled_module::CompiledFunction;
use crate::compiled_module::DeclInfo;
use crate::compiled_module::ModuleAssign;
use crate::compiled_module::Port;
use crate::packed::rewrite_packed_stmt;
use crate::sim_observer::SimObserver;
use crate::sv_ast::AlwaysFf;
use crate::sv_ast::Lhs;
use crate::sv_ast::ModuleItem;
use crate::sv_ast::Span;
use crate::sv_ast::Stmt;

/// Immutable logic and source metadata for one elaborated clock domain.
/// Construct it with [`crate::compile_pipeline_module`] or
/// [`crate::compile_pipeline_module_with_top`] so observer control flow is
/// preserved alongside the individual display actions.
#[derive(Debug, Clone)]
pub struct CompiledPipelineModule {
    pub module_name: String,
    pub clk_name: String,
    pub combo: crate::compiled_module::CompiledModule,
    pub seqs: Vec<crate::compiled_module::CompiledSeqBlock>,
    pub seq_spans: Vec<Span>,
    /// One entry per display for callers inspecting individual actions.
    pub observers: Vec<SimObserver>,
    /// Preserve shared guards so simulation evaluates each reached condition
    /// once.
    pub(crate) observer_blocks: Vec<AlwaysFf>,
    pub observer_spans: Vec<Span>,
    pub fn_meta: BTreeMap<String, FunctionMeta>,
}

#[derive(Debug, Clone)]
pub struct FunctionMeta {
    pub def_span: Span,
    pub body_span: Span,
    pub scaffold_spans: Vec<Span>,
    pub arms: Vec<FunctionArmMeta>,
    pub assign_expr_span: Option<Span>,
}

#[derive(Debug, Clone)]
pub struct FunctionArmMeta {
    pub arm_span: Span,
    pub value_span: Span,
}

impl CompiledPipelineModule {
    /// An unknown value of the declared type for each register in the tree.
    pub fn initial_state_x(&self) -> crate::compiled_module::State {
        let mut out = BTreeMap::new();
        for seq in &self.seqs {
            for name in &seq.state_regs {
                let info = seq.decls.get(name).expect("decl checked");
                out.insert(
                    name.clone(),
                    Value4::new(
                        info.width,
                        info.signedness,
                        vec![LogicBit::X; info.width as usize],
                    ),
                );
            }
        }
        out
    }
}

pub fn compile_pipeline_module(src: &str) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_options(src, None, &BTreeSet::new(), true)
}

pub fn compile_pipeline_module_without_spans(src: &str) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_options(src, None, &BTreeSet::new(), false)
}

pub fn compile_pipeline_module_with_defines(
    src: &str,
    defines: &BTreeSet<String>,
) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_options(src, None, defines, true)
}

/// Compiles a named pipeline and its reachable, single-clock hierarchy.
pub fn compile_pipeline_module_with_top(src: &str, top: &str) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_top_and_defines(src, top, &BTreeSet::new())
}

/// Compiles a named hierarchy without retaining the coverage expression trees.
pub fn compile_pipeline_module_with_top_without_spans(
    src: &str,
    top: &str,
) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_options(src, Some(top), &BTreeSet::new(), false)
}

/// Compiles a named pipeline top with the given preprocessor symbols enabled.
pub fn compile_pipeline_module_with_top_and_defines(
    src: &str,
    top: &str,
    defines: &BTreeSet<String>,
) -> Result<CompiledPipelineModule> {
    compile_pipeline_module_with_options(src, Some(top), defines, true)
}

fn compile_pipeline_module_with_options(
    src: &str,
    top: Option<&str>,
    defines: &BTreeSet<String>,
    preserve_spans: bool,
) -> Result<CompiledPipelineModule> {
    let (parsed, hierarchical) = if let Some(name) = top {
        let modules = crate::sv_parser::parse_pipeline_modules(src, defines)?;
        let parsed = crate::hierarchy::elaborate_top(src, name, &modules)?;
        let hierarchical = modules[name]
            .items
            .iter()
            .any(|item| matches!(item, ModuleItem::Instance { .. }));
        (parsed, hierarchical)
    } else {
        let mut module = crate::sv_parser::parse_pipeline_module_with_defines(src, defines)?;
        module.items = crate::generate_constructs::elaborate_pipeline_items(
            src,
            &module.params,
            &module.items,
        )?;
        (module, false)
    };
    let items = &parsed.items;

    let module_name = parsed.name.clone();

    let (input_ports_all, output_ports, mut decls) =
        crate::compiled_module::lower_ports(&parsed.ports);

    let mut assigns: Vec<ModuleAssign> = Vec::new();
    let mut functions: BTreeMap<String, CompiledFunction> = BTreeMap::new();
    let mut always_ffs: Vec<(crate::sv_ast::AlwaysFf, Span)> = Vec::new();
    let mut fn_meta: BTreeMap<String, FunctionMeta> = BTreeMap::new();
    let mut observers: Vec<SimObserver> = Vec::new();
    let mut observer_blocks = Vec::new();
    let mut observer_spans: Vec<Span> = Vec::new();

    crate::compiled_module::extend_decls_from_items(
        items, &mut decls, /* reject_duplicates= */ true,
    )?;

    for it in items {
        match it {
            ModuleItem::Decl { .. } => {}
            ModuleItem::Assign {
                lhs,
                rhs,
                rhs_spanned,
                rhs_span,
                ..
            } => {
                assigns.push(crate::compiled_module::lower_assign(
                    lhs,
                    rhs,
                    rhs_spanned,
                    *rhs_span,
                    &decls,
                    preserve_spans,
                )?);
            }
            ModuleItem::Function {
                func: f,
                span,
                body_span,
                begin_span,
                end_span,
            } => {
                if functions.contains_key(&f.name) {
                    return Err(Error::Parse(format!("duplicate function `{}`", f.name)));
                }
                if fn_meta.contains_key(&f.name) {
                    return Err(Error::Parse(format!(
                        "duplicate function meta `{}`",
                        f.name
                    )));
                }
                functions.insert(
                    f.name.clone(),
                    crate::compiled_module::lower_function(f, &decls, preserve_spans)?,
                );

                let mut arms_meta: Vec<FunctionArmMeta> = Vec::new();
                let mut assign_expr_span: Option<Span> = None;
                let mut scaffold_spans: Vec<Span> = Vec::new();
                match &f.body {
                    crate::sv_ast::FunctionBody::UniqueCasez {
                        casez_span,
                        endcase_span,
                        arms,
                        ..
                    } => {
                        scaffold_spans.extend(*begin_span);
                        scaffold_spans.push(*casez_span);
                        scaffold_spans.push(*endcase_span);
                        scaffold_spans.extend(*end_span);
                        for a in arms {
                            arms_meta.push(FunctionArmMeta {
                                arm_span: a.arm_span,
                                value_span: a.value_span,
                            });
                        }
                    }
                    crate::sv_ast::FunctionBody::Assign { value_span, .. } => {
                        scaffold_spans.extend(*begin_span);
                        scaffold_spans.extend(*end_span);
                        assign_expr_span = Some(*value_span);
                    }
                    crate::sv_ast::FunctionBody::Procedure { assigns } => {
                        scaffold_spans.extend(*begin_span);
                        // This form is a straight-line list of assignments.
                        scaffold_spans.extend(assigns.iter().map(|a| a.value_span));
                        scaffold_spans.extend(*end_span);
                    }
                }
                fn_meta.insert(
                    f.name.clone(),
                    FunctionMeta {
                        def_span: *span,
                        body_span: *body_span,
                        scaffold_spans,
                        arms: arms_meta,
                        assign_expr_span,
                    },
                );
            }
            ModuleItem::AlwaysFf {
                always_ff: af,
                span,
            } => {
                always_ffs.push((
                    crate::sv_ast::AlwaysFf {
                        clk_name: af.clk_name.clone(),
                        body: rewrite_packed_stmt(af.body.clone(), &decls)?,
                    },
                    *span,
                ));
            }
            ModuleItem::GenerateFor { .. } | ModuleItem::GenerateIf { .. } => {
                unreachable!("pipeline items should be elaborated")
            }
            ModuleItem::Instance { .. } => {
                return Err(Error::Parse(
                    "module instances require compile_pipeline_module_with_top".into(),
                ));
            }
        }
    }

    let clk_name = pipeline_clock(&input_ports_all, &decls, &assigns, &always_ffs)?;

    // Partition always_ff blocks into zero or more stateful seq blocks and
    // observer blocks.
    let mut stateful: Vec<(crate::sv_ast::AlwaysFf, Span)> = Vec::new();
    for (af, af_span) in always_ffs {
        let has_nba = stmt_contains_nba(&af.body);
        let has_disp = stmt_contains_display(&af.body);
        if has_nba {
            if has_disp {
                return Err(Error::Parse(
                    "mixed nba assigns and $display in one always_ff is not supported".to_string(),
                ));
            }
            stateful.push((af, af_span));
        } else if has_disp {
            observers.extend(crate::sim_observer::extract_observers(
                &af.clk_name,
                &af.body,
            )?);
            observer_blocks.push(af);
            observer_spans.push(af_span);
        } else {
            // Empty / unsupported: ignore (v1).
        }
    }

    let input_ports: Vec<Port> = input_ports_all
        .into_iter()
        .filter(|p| p.name != clk_name)
        .collect();

    let combo = crate::compiled_module::CompiledModule {
        module_name: module_name.clone(),
        consts: parsed.params.clone(),
        input_ports,
        output_ports,
        decls: decls.clone(),
        assigns,
        functions,
    };

    let seq_spans: Vec<Span> = stateful.iter().map(|(_, span)| *span).collect();
    let mut groups: Vec<(BTreeSet<String>, Vec<Stmt>)> = Vec::new();
    // Each standalone seq block owns its declaration table. Keep a single
    // NBA region across instances to avoid copying the entire elaborated
    // design for every child. Retain flat modules' existing group boundaries.
    for (af, _af_span) in stateful {
        if hierarchical && let Some((regs, bodies)) = groups.first_mut() {
            collect_state_regs(&af.body, regs);
            bodies.push(af.body);
            continue;
        }
        let mut regs = BTreeSet::new();
        collect_state_regs(&af.body, &mut regs);
        let mut hits = Vec::new();
        for (idx, (group_regs, _)) in groups.iter().enumerate() {
            if !group_regs.is_disjoint(&regs) {
                hits.push(idx);
            }
        }

        if hits.is_empty() {
            groups.push((regs, vec![af.body]));
            continue;
        }

        let first = hits[0];
        groups[first].0.extend(regs);
        groups[first].1.push(af.body);
        for idx in hits.into_iter().skip(1).rev() {
            let (other_regs, other_bodies) = groups.remove(idx);
            groups[first].0.extend(other_regs);
            groups[first].1.extend(other_bodies);
        }
    }

    // An output connection drives its entire destination. Reject a second
    // clocked driver instead of hiding the committed value on every settle.
    let registers: BTreeSet<_> = groups
        .iter()
        .flat_map(|(regs, _)| regs.iter().map(String::as_str))
        .collect();
    for assign in &combo.assigns {
        if let Lhs::Ident(name) = &assign.lhs
            && registers.contains(name.as_str())
        {
            return Err(Error::Parse(format!(
                "state register `{name}` also has a continuous driver"
            )));
        }
    }
    let mut seqs: Vec<crate::compiled_module::CompiledSeqBlock> = Vec::with_capacity(groups.len());
    for (state_regs, bodies) in groups {
        for r in &state_regs {
            if !decls.contains_key(r) {
                return Err(Error::Parse(format!(
                    "state reg `{}` must have a `logic` declaration in v1",
                    r
                )));
            }
        }
        seqs.push(crate::compiled_module::CompiledSeqBlock {
            module_name: module_name.clone(),
            clk_name: clk_name.clone(),
            consts: parsed.params.clone(),
            decls: decls.clone(),
            state_regs,
            body: Stmt::Begin(bodies),
        });
    }

    Ok(CompiledPipelineModule {
        module_name,
        clk_name,
        combo,
        seqs,
        seq_spans,
        observers,
        observer_blocks,
        observer_spans,
        fn_meta,
    })
}

/// Trace each event control through scalar port connections and wire aliases.
/// Combinational clock expressions and separate clock domains need an event
/// simulator. Treating either as one unconditional edge would silently update
/// the wrong registers.
fn pipeline_clock(
    inputs: &[Port],
    decls: &BTreeMap<String, DeclInfo>,
    assigns: &[ModuleAssign],
    blocks: &[(AlwaysFf, Span)],
) -> Result<String> {
    if blocks.is_empty() {
        return inputs.iter().find(|p| p.name == "clk" && p.width == 1)
            .map(|p| p.name.clone())
            .ok_or_else(|| Error::Parse(
                "no always_ff clock found and no `clk` input port; pass a module with an input named `clk`".into(),
            ));
    }

    let mut roots: BTreeMap<&str, &str> = inputs
        .iter()
        .filter(|p| p.width == 1)
        .map(|p| (p.name.as_str(), p.name.as_str()))
        .collect();
    let mut aliases = BTreeMap::new();
    if blocks
        .iter()
        .any(|(af, _)| !roots.contains_key(af.clk_name.as_str()))
    {
        for assign in assigns {
            if let (Lhs::Ident(lhs), Expr::Ident(rhs)) = (&assign.lhs, &assign.rhs)
                && decls.get(lhs).is_some_and(|d| d.width == 1)
            {
                aliases.insert(lhs.as_str(), rhs.as_str());
            }
        }
    }
    let mut clock = None;
    for (af, _) in blocks {
        let mut name = af.clk_name.as_str();
        let mut path = BTreeSet::new();
        while !roots.contains_key(name) {
            if !path.insert(name) {
                return Err(Error::Parse(format!(
                    "clock alias cycle at `{name}` for `{}`",
                    af.clk_name
                )));
            }
            name = aliases.get(name).copied().ok_or_else(|| Error::Parse(format!(
                "clock `{}` must connect to a scalar top input through simple signal aliases (stopped at `{name}`)", af.clk_name
            )))?;
        }
        let root = roots[name];
        for alias in path {
            roots.insert(alias, root);
        }
        if let Some(expected) = clock
            && root != expected
        {
            return Err(Error::Parse(format!(
                "always_ff clock mismatch: `{}` resolves to `{root}` but expected `{expected}`",
                af.clk_name
            )));
        }
        clock = Some(root);
    }
    Ok(clock.expect("at least one clocked block").to_owned())
}

fn stmt_contains_nba(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Begin(stmts) => stmts.iter().any(stmt_contains_nba),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_contains_nba(then_branch)
                || else_branch
                    .as_ref()
                    .map(|e| stmt_contains_nba(e))
                    .unwrap_or(false)
        }
        Stmt::NbaAssign { .. } => true,
        Stmt::Display { .. } => false,
        Stmt::Empty => false,
    }
}

fn stmt_contains_display(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Begin(stmts) => stmts.iter().any(stmt_contains_display),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_contains_display(then_branch)
                || else_branch
                    .as_ref()
                    .map(|e| stmt_contains_display(e))
                    .unwrap_or(false)
        }
        Stmt::NbaAssign { .. } => false,
        Stmt::Display { .. } => true,
        Stmt::Empty => false,
    }
}

fn collect_state_regs(stmt: &Stmt, out: &mut BTreeSet<String>) {
    match stmt {
        Stmt::Begin(stmts) => {
            for s in stmts {
                collect_state_regs(s, out);
            }
        }
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_state_regs(then_branch, out);
            if let Some(e) = else_branch {
                collect_state_regs(e, out);
            }
        }
        Stmt::NbaAssign { lhs, .. } => {
            // Even a write selecting no bits can read the register on its
            // RHS. A standalone block needs its initial value in scope.
            out.insert(lhs.base().to_owned());
        }
        Stmt::Display { .. } => {}
        Stmt::Empty => {}
    }
}
