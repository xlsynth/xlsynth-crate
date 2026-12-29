// SPDX-License-Identifier: Apache-2.0

//! Query parsing and matching helpers for simple PIR expression patterns.

use std::collections::HashMap;
use xlsynth_pir::ir;
use xlsynth_pir::ir_utils;
use xlsynth_pir::ir_utils::Users;
use xlsynth_pir::{IrBits, IrValue};

mod parser;

use self::parser::QueryParser;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceholderExpr {
    pub name: String,
    pub ty: Option<ir::Type>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryExpr {
    Placeholder(PlaceholderExpr),
    Number(u64),
    Numeric(NumericExpr),
    /// Variadic wildcard for matching n-ary operand lists in operator matchers.
    ///
    /// Used in query syntax as `...` inside an operator argument list, e.g.:
    /// - `nor(..., a, ...)` matches any-arity `nor` whose operands contain `a`.
    /// - `nor(a, ...)` matches any-arity `nor` whose first operand is `a`.
    /// - `nor(..., a)` matches any-arity `nor` whose last operand is `a`.
    Ellipsis,
    Matcher(MatcherExpr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatcherExpr {
    pub kind: MatcherKind,
    pub user_count: Option<usize>,
    pub operand_match_mode: OperandMatchMode,
    pub args: Vec<QueryExpr>,
    pub named_args: Vec<NamedArg>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperandMatchMode {
    Ordered,
    CommutativeBinary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatcherKind {
    AnyCmp,
    AnyMul,
    Users,
    /// Numeric helper: yields the bit width of a bound placeholder node.
    ///
    /// This is not a node matcher; it is only valid in numeric named-arg
    /// contexts like `start=$width(x)` or `width=$width(x)`.
    Width,
    /// Helper matcher: matches a literal node that is all ones for its
    /// bit-width.
    AllOnes,
    /// Helper matcher: matches a literal node with low N bits set and upper
    /// bits clear.
    MaskLow,
    Msb,
    OpName(String),
    Literal {
        predicate: Option<LiteralPredicate>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiteralPredicate {
    Pow2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedArg {
    pub name: String,
    pub value: NamedArgValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NamedArgValue {
    Bool(bool),
    Number(usize),
    Any,
    String(String),
    Numeric(NumericPattern),
    Expr(QueryExpr),
    ExprList(Vec<QueryExpr>),
    DefaultOption(DefaultOptionPattern),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefaultOptionPattern {
    Any,
    None,
    Some(Box<QueryExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumericExpr {
    Number(u64),
    Width(PlaceholderExpr),
    Add(Box<NumericExpr>, Box<NumericExpr>),
    Sub(Box<NumericExpr>, Box<NumericExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumericPattern {
    Any,
    Exact(usize),
    Expr(NumericExpr),
    Capture(String),
}

impl MatcherKind {
    pub fn from_opname_and_predicate(
        opname: &str,
        predicate: Option<String>,
    ) -> Result<Self, String> {
        if opname == "literal" {
            let predicate = match predicate.as_deref() {
                None => None,
                Some("pow2") => Some(LiteralPredicate::Pow2),
                Some(other) => {
                    return Err(format!(
                        "unknown literal predicate [{}]; supported: [pow2]",
                        other
                    ));
                }
            };
            Ok(MatcherKind::Literal { predicate })
        } else if opname == "msb" {
            if let Some(pred) = predicate {
                Err(format!(
                    "unknown bracket clause [{}] for operator {}; only user-count constraints like [1u] are supported",
                    pred, opname
                ))
            } else {
                Ok(MatcherKind::Msb)
            }
        } else if let Some(pred) = predicate {
            Err(format!(
                "unknown bracket clause [{}] for operator {}; only user-count constraints like [1u] are supported",
                pred, opname
            ))
        } else {
            Ok(MatcherKind::OpName(opname.to_string()))
        }
    }
}

/// Parses a query expression string into an AST.
pub fn parse_query(input: &str) -> Result<QueryExpr, String> {
    let mut parser = QueryParser::new(input);
    let expr = parser.parse_expr()?;
    parser.skip_ws();
    if !parser.is_done() {
        return Err(parser.error_at("unexpected trailing input"));
    }
    validate_query(&expr)?;
    Ok(expr)
}

/// Validates that a query AST uses only supported matcher placements and value
/// representations.
pub fn validate_query(expr: &QueryExpr) -> Result<(), String> {
    validate_ellipsis_placement(expr)?;
    validate_width_matcher_placement(expr)?;
    validate_operand_match_mode(expr)?;
    Ok(())
}

fn validate_ellipsis_placement(expr: &QueryExpr) -> Result<(), String> {
    fn walk(expr: &QueryExpr, ellipsis_allowed_here: bool) -> Result<(), String> {
        match expr {
            QueryExpr::Ellipsis => {
                if ellipsis_allowed_here {
                    Ok(())
                } else {
                    Err("ellipsis '...' is only valid inside an operator argument list".to_string())
                }
            }
            QueryExpr::Placeholder(_) | QueryExpr::Number(_) | QueryExpr::Numeric(_) => Ok(()),
            QueryExpr::Matcher(m) => {
                // Only explicit operator matchers (e.g. `nor(...)`) support
                // ellipsis.
                let allow_in_args = matches!(m.kind, MatcherKind::OpName(_));
                for a in &m.args {
                    walk(a, allow_in_args)?;
                }

                // Named args usually never support ellipsis; they are not
                // operand lists.
                //
                // Exception: select-like nodes expose `cases=[...]` which is
                // explicitly an operand list, and ellipsis
                // provides useful "any arity" matching.
                for na in &m.named_args {
                    match &na.value {
                        NamedArgValue::Any
                        | NamedArgValue::Bool(_)
                        | NamedArgValue::Number(_)
                        | NamedArgValue::String(_) => {}
                        NamedArgValue::Numeric(_) => {}
                        NamedArgValue::Expr(e) => walk(e, /* ellipsis_allowed_here= */ false)?,
                        NamedArgValue::DefaultOption(DefaultOptionPattern::Some(e)) => {
                            walk(e, /* ellipsis_allowed_here= */ false)?
                        }
                        NamedArgValue::DefaultOption(
                            DefaultOptionPattern::Any | DefaultOptionPattern::None,
                        ) => {}
                        NamedArgValue::ExprList(es) => {
                            let allow_in_list = na.name.as_str() == "cases";
                            for e in es {
                                walk(e, /* ellipsis_allowed_here= */ allow_in_list)?;
                            }
                        }
                    }
                }

                Ok(())
            }
        }
    }

    walk(expr, /* ellipsis_allowed_here= */ false)
}

fn validate_width_matcher_placement(expr: &QueryExpr) -> Result<(), String> {
    fn validate_width_args(m: &MatcherExpr) -> Result<(), String> {
        // `$width(...)` is a numeric helper; its argument must be a placeholder
        // reference to an already-bound node.
        if m.args.len() != 1 {
            return Err("$width(...) expects exactly 1 argument".to_string());
        }
        match &m.args[0] {
            QueryExpr::Placeholder(p) => {
                if p.name == "_" {
                    return Err(
                        "$width(_) is not supported because '_' does not create a binding"
                            .to_string(),
                    );
                }
            }
            _ => {
                return Err(
                    "$width(...) expects a single placeholder identifier argument".to_string(),
                );
            }
        }
        Ok(())
    }

    fn validate_numeric_expr(expr: &NumericExpr) -> Result<(), String> {
        match expr {
            NumericExpr::Number(_) => Ok(()),
            NumericExpr::Width(placeholder) => {
                if placeholder.name == "_" {
                    return Err(
                        "$width(_) is not supported because '_' does not create a binding"
                            .to_string(),
                    );
                }
                Ok(())
            }
            NumericExpr::Add(lhs, rhs) | NumericExpr::Sub(lhs, rhs) => {
                validate_numeric_expr(lhs)?;
                validate_numeric_expr(rhs)?;
                Ok(())
            }
        }
    }

    fn validate_numeric_pattern(pattern: &NumericPattern) -> Result<(), String> {
        match pattern {
            NumericPattern::Any | NumericPattern::Exact(_) => Ok(()),
            NumericPattern::Expr(expr) => validate_numeric_expr(expr),
            NumericPattern::Capture(name) => {
                if name == "_" {
                    Err(
                        "$num(_) is not supported because '_' does not create a binding"
                            .to_string(),
                    )
                } else {
                    Ok(())
                }
            }
        }
    }

    fn walk(expr: &QueryExpr, width_allowed_here: bool) -> Result<(), String> {
        match expr {
            QueryExpr::Ellipsis | QueryExpr::Placeholder(_) | QueryExpr::Number(_) => Ok(()),
            QueryExpr::Numeric(expr) => {
                if width_allowed_here {
                    validate_numeric_expr(expr)?;
                }
                Ok(())
            }
            QueryExpr::Matcher(m) => {
                if matches!(m.kind, MatcherKind::Width) && !width_allowed_here {
                    return Err(
                        "$width(...) is only valid as a numeric expression for start=/width="
                            .to_string(),
                    );
                }

                if matches!(m.kind, MatcherKind::Width) {
                    validate_width_args(m)?;
                }

                if matches!(m.kind, MatcherKind::AllOnes) {
                    if !m.args.is_empty() {
                        return Err("$all_ones() expects 0 arguments".to_string());
                    }
                    return Ok(());
                }

                if matches!(m.kind, MatcherKind::MaskLow) {
                    if m.args.len() != 1 {
                        return Err("$mask_low(...) expects exactly 1 argument".to_string());
                    }
                    let QueryExpr::Numeric(expr) = &m.args[0] else {
                        return Err(
                            "$mask_low(...) expects a numeric expression argument".to_string()
                        );
                    };
                    validate_numeric_expr(expr)?;
                    return Ok(());
                }

                // Width is never allowed in positional operand lists; it
                // doesn't match nodes.
                for a in &m.args {
                    walk(a, /* width_allowed_here= */ false)?;
                }

                // Allow width only in the numeric named args where we know how
                // to interpret it.
                for na in &m.named_args {
                    if is_numeric_named_arg_name(na.name.as_str()) {
                        let NamedArgValue::Numeric(pattern) = &na.value else {
                            return Err(format!(
                                "numeric named arg '{}' must use a numeric pattern",
                                na.name
                            ));
                        };
                        validate_numeric_pattern(pattern)?;
                        continue;
                    }

                    match &na.value {
                        NamedArgValue::Any
                        | NamedArgValue::Bool(_)
                        | NamedArgValue::Number(_)
                        | NamedArgValue::String(_) => {}
                        NamedArgValue::Numeric(_) => {
                            return Err(format!(
                                "numeric pattern is only valid for numeric named arg '{}'",
                                na.name
                            ));
                        }
                        NamedArgValue::Expr(e) => {
                            walk(e, /* width_allowed_here= */ false)?;
                        }
                        NamedArgValue::DefaultOption(DefaultOptionPattern::Some(e)) => {
                            walk(e, /* width_allowed_here= */ false)?;
                        }
                        NamedArgValue::DefaultOption(
                            DefaultOptionPattern::Any | DefaultOptionPattern::None,
                        ) => {}
                        NamedArgValue::ExprList(es) => {
                            for e in es {
                                walk(e, /* width_allowed_here= */ false)?;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }
    walk(expr, /* width_allowed_here= */ false)
}

fn validate_operand_match_mode(expr: &QueryExpr) -> Result<(), String> {
    fn is_supported_commutative_operator(kind: &MatcherKind) -> bool {
        let MatcherKind::OpName(opname) = kind else {
            return false;
        };
        // Queries also allow either operand order when matching partial
        // products, without rewriting the two result components.
        matches!(opname.as_str(), "umulp" | "smulp")
            || ir::operator_to_binop(opname).is_some_and(ir::Binop::is_commutative)
            || ir::operator_to_nary_op(opname).is_some_and(ir::NaryOp::is_commutative)
    }

    fn walk(expr: &QueryExpr) -> Result<(), String> {
        match expr {
            QueryExpr::Ellipsis
            | QueryExpr::Placeholder(_)
            | QueryExpr::Number(_)
            | QueryExpr::Numeric(_) => Ok(()),
            QueryExpr::Matcher(m) => {
                if m.operand_match_mode == OperandMatchMode::CommutativeBinary {
                    if !is_supported_commutative_operator(&m.kind) {
                        return Err(
                            "[comm] is only supported on known commutative concrete operators"
                                .to_string(),
                        );
                    }
                    if m.args.len() != 2 || m.args.iter().any(|a| matches!(a, QueryExpr::Ellipsis))
                    {
                        return Err(
                            "[comm] matchers must have exactly two non-ellipsis arguments"
                                .to_string(),
                        );
                    }
                }

                for arg in &m.args {
                    walk(arg)?;
                }
                for named_arg in &m.named_args {
                    match &named_arg.value {
                        NamedArgValue::Any
                        | NamedArgValue::Bool(_)
                        | NamedArgValue::Number(_)
                        | NamedArgValue::String(_)
                        | NamedArgValue::Numeric(_)
                        | NamedArgValue::DefaultOption(
                            DefaultOptionPattern::Any | DefaultOptionPattern::None,
                        ) => {}
                        NamedArgValue::Expr(e) => walk(e)?,
                        NamedArgValue::DefaultOption(DefaultOptionPattern::Some(e)) => walk(e)?,
                        NamedArgValue::ExprList(es) => {
                            for e in es {
                                walk(e)?;
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }

    walk(expr)
}

/// Finds all node references in `f` that satisfy the query expression.
pub fn find_matching_nodes(f: &ir::NodeGraph, query: &QueryExpr) -> Vec<ir::NodeRef> {
    validate_query(query).expect("invalid query AST");
    let users = ir_utils::compute_users(f);
    let mut matches = Vec::new();
    for (index, _node) in f.nodes.iter().enumerate() {
        let node_ref = ir::NodeRef { index };
        let bindings = HashMap::new();
        if !match_solutions(query, f, &users, node_ref, &bindings).is_empty() {
            matches.push(node_ref);
        }
    }
    matches
}

/// Returns true if `query` matches the given node. This is expensive: O(n) with
/// the number of nodes in the function.
pub fn matches_node(f: &ir::NodeGraph, query: &QueryExpr, node_ref: ir::NodeRef) -> bool {
    validate_query(query).expect("invalid query AST");
    let users = ir_utils::compute_users(f);
    let bindings = HashMap::new();
    !match_solutions(query, f, &users, node_ref, &bindings).is_empty()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Binding {
    Node(ir::NodeRef),
    LiteralValue { value: IrValue, ty: ir::Type },
    NumericValue(usize),
}

type Bindings = HashMap<String, Binding>;

pub(crate) type QueryBindings = HashMap<String, Binding>;

/// Returns all binding environments that satisfy `query` at `node_ref`.
pub(crate) fn find_root_query_bindings(
    query: &QueryExpr,
    f: &ir::NodeGraph,
    users: &Users,
    node_ref: ir::NodeRef,
) -> Vec<QueryBindings> {
    validate_query(query).expect("invalid query AST");
    let bindings = HashMap::new();
    match_solutions(query, f, users, node_ref, &bindings)
}

/// Returns the set of binding environments that satisfy `expr` at `node_ref`,
/// starting from `bindings`.
fn match_solutions(
    expr: &QueryExpr,
    f: &ir::NodeGraph,
    users: &Users,
    node_ref: ir::NodeRef,
    bindings: &Bindings,
) -> Vec<Bindings> {
    match expr {
        QueryExpr::Ellipsis => vec![],
        QueryExpr::Placeholder(placeholder) => {
            if let Some(ty) = &placeholder.ty {
                if f.get_node_ty(node_ref) != ty {
                    return vec![];
                }
            }

            if placeholder.name == "_" {
                // Wildcard: matches any node without creating/consulting a
                // binding.
                return vec![bindings.clone()];
            }
            match bindings.get(&placeholder.name) {
                Some(existing) => match existing {
                    Binding::Node(existing_node_ref) if *existing_node_ref == node_ref => {
                        vec![bindings.clone()]
                    }
                    _ => vec![],
                },
                None => {
                    let mut out = bindings.clone();
                    out.insert(placeholder.name.clone(), Binding::Node(node_ref));
                    vec![out]
                }
            }
        }
        QueryExpr::Number(number) => match f.get_node(node_ref).payload {
            ir::NodePayload::Literal(ref value) => {
                if literal_matches_number(value, *number) {
                    vec![bindings.clone()]
                } else {
                    vec![]
                }
            }
            _ => vec![],
        },
        QueryExpr::Numeric(_) => vec![],
        QueryExpr::Matcher(matcher) => {
            if matches!(matcher.kind, MatcherKind::AllOnes) {
                if !matcher.args.is_empty() {
                    return vec![];
                }
                let ir::NodePayload::Literal(value) = &f.get_node(node_ref).payload else {
                    return vec![];
                };
                let width = f.get_node(node_ref).ty.bit_count();
                if literal_is_all_ones(value, width) {
                    return vec![bindings.clone()];
                }
                return vec![];
            }
            if matches!(matcher.kind, MatcherKind::MaskLow) {
                if matcher.args.len() != 1 {
                    return vec![];
                }
                let QueryExpr::Numeric(expr) = &matcher.args[0] else {
                    return vec![];
                };
                let Some(low_bits) = eval_numeric_expr(expr, f, bindings) else {
                    return vec![];
                };
                let ir::NodePayload::Literal(value) = &f.get_node(node_ref).payload else {
                    return vec![];
                };
                if literal_is_mask_low(value, low_bits) {
                    return vec![bindings.clone()];
                }
                return vec![];
            }
            if matches!(matcher.kind, MatcherKind::Users) {
                if matcher.args.len() != 1 {
                    return vec![];
                }
                let node = f.get_node(node_ref);
                let operands = ir_utils::operands(&node.payload);
                let mut out = Vec::new();
                for operand in operands {
                    out.extend(match_solutions(
                        &matcher.args[0],
                        f,
                        users,
                        operand,
                        bindings,
                    ));
                }
                return out;
            }
            let node = f.get_node(node_ref);
            if !matches_kind(&matcher.kind, &node.payload) {
                return vec![];
            }
            if matches!(matcher.kind, MatcherKind::Msb) && !matches_msb_slice(f, &node.payload) {
                return vec![];
            }
            if let Some(expected_users) = matcher.user_count {
                let actual_users = users.get(&node_ref).map(|set| set.len()).unwrap_or(0);
                if actual_users != expected_users {
                    return vec![];
                }
            }
            if let MatcherKind::Literal { predicate } = matcher.kind {
                let mut out = Vec::new();
                for b in match_named_args_solutions(
                    &matcher.named_args,
                    &node.payload,
                    f,
                    users,
                    node_ref,
                    bindings,
                ) {
                    out.extend(match_literal_solutions(
                        predicate,
                        &matcher.args,
                        &node.ty,
                        &node.payload,
                        &b,
                    ));
                }
                return out;
            }
            let operands = ir_utils::operands(&node.payload);
            // Important: match operands first (binding placeholders), then
            // evaluate named args. This allows named args like
            // `start=$width(t)` to refer to placeholders
            // bound within the operand expressions.
            let mut out = Vec::new();
            let operand_bindings =
                match_matcher_args_solutions(matcher, &operands, f, users, bindings);
            for b in operand_bindings {
                out.extend(match_named_args_solutions(
                    &matcher.named_args,
                    &node.payload,
                    f,
                    users,
                    node_ref,
                    &b,
                ));
            }
            out
        }
    }
}

fn match_matcher_args_solutions(
    matcher: &MatcherExpr,
    operands: &[ir::NodeRef],
    f: &ir::NodeGraph,
    users: &Users,
    bindings: &Bindings,
) -> Vec<Bindings> {
    match matcher.operand_match_mode {
        OperandMatchMode::Ordered => {
            match_args_solutions(&matcher.args, operands, f, users, bindings)
        }
        OperandMatchMode::CommutativeBinary => {
            if matcher.args.len() != 2 || operands.len() != 2 {
                return vec![];
            }
            let mut out = match_args_solutions(&matcher.args, operands, f, users, bindings);
            let swapped = [operands[1], operands[0]];
            out.extend(match_args_solutions(
                &matcher.args,
                &swapped,
                f,
                users,
                bindings,
            ));
            out
        }
    }
}

fn match_literal_solutions(
    predicate: Option<LiteralPredicate>,
    args: &[QueryExpr],
    node_ty: &ir::Type,
    payload: &ir::NodePayload,
    bindings: &Bindings,
) -> Vec<Bindings> {
    let ir::NodePayload::Literal(value) = payload else {
        return vec![];
    };

    if let Some(pred) = predicate {
        if !literal_satisfies_predicate(pred, value) {
            return vec![];
        }
    }

    if args.len() != 1 {
        return vec![];
    }

    match &args[0] {
        QueryExpr::Placeholder(placeholder) => {
            if let Some(ty) = &placeholder.ty {
                if node_ty != ty {
                    return vec![];
                }
            }

            if placeholder.name == "_" {
                // Wildcard literal argument: match any literal value without
                // binding.
                return vec![bindings.clone()];
            }

            match bindings.get(&placeholder.name) {
                Some(existing) => match existing {
                    Binding::LiteralValue {
                        value: existing_value,
                        ty: existing_ty,
                    } if *existing_value == *value && existing_ty == node_ty => {
                        vec![bindings.clone()]
                    }
                    _ => vec![],
                },
                None => {
                    let mut out = bindings.clone();
                    out.insert(
                        placeholder.name.clone(),
                        Binding::LiteralValue {
                            value: value.clone(),
                            ty: node_ty.clone(),
                        },
                    );
                    vec![out]
                }
            }
        }
        QueryExpr::Number(number) => {
            if literal_matches_number(value, *number) {
                vec![bindings.clone()]
            } else {
                vec![]
            }
        }
        QueryExpr::Numeric(_) => vec![],
        QueryExpr::Ellipsis => vec![],
        QueryExpr::Matcher(_) => vec![],
    }
}

fn literal_satisfies_predicate(pred: LiteralPredicate, value: &IrValue) -> bool {
    match pred {
        LiteralPredicate::Pow2 => {
            // Strict power-of-two: exactly one bit set; zero does not match.
            let Ok(bits) = value.to_bits() else {
                return false;
            };
            let mut set_bits: usize = 0;
            for i in 0..bits.get_bit_count() {
                let Ok(bit) = bits.get_bit(i) else {
                    return false;
                };
                if bit {
                    set_bits += 1;
                    if set_bits > 1 {
                        return false;
                    }
                }
            }
            set_bits == 1
        }
    }
}

fn literal_matches_number(value: &IrValue, number: u64) -> bool {
    let Ok(bits) = value.to_bits() else {
        return false;
    };
    let bit_count = bits.get_bit_count();

    if bit_count == 0 {
        return number == 0;
    }

    if number == 0 {
        for i in 0..bit_count {
            let Ok(bit) = bits.get_bit(i) else {
                return false;
            };
            if bit {
                return false;
            }
        }
        return true;
    }

    // Query numbers are widthless; treat them as an unsigned numeric value and
    // match literals whose upper bits are all zero beyond the value's u64
    // representation.
    if bit_count < 64 && (number >> bit_count) != 0 {
        return false;
    }

    let expected = IrBits::make_ubits(bit_count, number).unwrap();
    bits.equals(&expected)
}

fn literal_is_all_ones(value: &IrValue, width: usize) -> bool {
    let Ok(bits) = value.to_bits() else {
        return false;
    };
    if bits.get_bit_count() != width {
        return false;
    }
    for i in 0..width {
        let Ok(bit) = bits.get_bit(i) else {
            return false;
        };
        if !bit {
            return false;
        }
    }
    true
}

fn literal_is_mask_low(value: &IrValue, low_bits: usize) -> bool {
    let Ok(bits) = value.to_bits() else {
        return false;
    };
    let bit_count = bits.get_bit_count();
    if low_bits > bit_count {
        return false;
    }
    for i in 0..low_bits {
        let Ok(bit) = bits.get_bit(i) else {
            return false;
        };
        if !bit {
            return false;
        }
    }
    for i in low_bits..bit_count {
        let Ok(bit) = bits.get_bit(i) else {
            return false;
        };
        if bit {
            return false;
        }
    }
    true
}

fn eval_numeric_expr(expr: &NumericExpr, f: &ir::NodeGraph, bindings: &Bindings) -> Option<usize> {
    fn eval_inner(expr: &NumericExpr, f: &ir::NodeGraph, bindings: &Bindings) -> Option<i64> {
        match expr {
            NumericExpr::Number(number) => i64::try_from(*number).ok(),
            NumericExpr::Width(placeholder) => {
                let node_ref = match bindings.get(&placeholder.name) {
                    Some(Binding::Node(nr)) => *nr,
                    _ => return None,
                };
                if let Some(ty) = &placeholder.ty {
                    if f.get_node_ty(node_ref) != ty {
                        return None;
                    }
                }
                i64::try_from(f.get_node_ty(node_ref).bit_count()).ok()
            }
            NumericExpr::Add(lhs, rhs) => {
                let lhs = eval_inner(lhs, f, bindings)?;
                let rhs = eval_inner(rhs, f, bindings)?;
                lhs.checked_add(rhs)
            }
            NumericExpr::Sub(lhs, rhs) => {
                let lhs = eval_inner(lhs, f, bindings)?;
                let rhs = eval_inner(rhs, f, bindings)?;
                lhs.checked_sub(rhs)
            }
        }
    }

    let value = eval_inner(expr, f, bindings)?;
    if value < 0 {
        return None;
    }
    usize::try_from(value).ok()
}

/// Matches the query arguments against a node's operands.
fn match_args_solutions(
    args: &[QueryExpr],
    operands: &[ir::NodeRef],
    f: &ir::NodeGraph,
    users: &Users,
    bindings: &Bindings,
) -> Vec<Bindings> {
    if args.is_empty() {
        return vec![bindings.clone()];
    }
    if args.iter().any(|a| matches!(a, QueryExpr::Ellipsis)) {
        return match_args_with_ellipsis_solutions(args, operands, f, users, bindings);
    }
    if args.len() == 1 {
        let mut out = Vec::new();
        for operand in operands {
            out.extend(match_solutions(&args[0], f, users, *operand, bindings));
        }
        return out;
    }
    if args.len() != operands.len() {
        return vec![];
    }
    let mut partials = vec![bindings.clone()];
    for (arg, operand) in args.iter().zip(operands.iter()) {
        let mut next = Vec::new();
        for b in &partials {
            next.extend(match_solutions(arg, f, users, *operand, b));
        }
        if next.is_empty() {
            return vec![];
        }
        partials = next;
    }
    partials
}

fn match_args_with_ellipsis_solutions(
    pattern: &[QueryExpr],
    operands: &[ir::NodeRef],
    f: &ir::NodeGraph,
    users: &Users,
    bindings: &Bindings,
) -> Vec<Bindings> {
    fn non_ellipsis_count(p: &[QueryExpr]) -> usize {
        p.iter()
            .filter(|e| !matches!(e, QueryExpr::Ellipsis))
            .count()
    }

    fn go(
        pattern: &[QueryExpr],
        operands: &[ir::NodeRef],
        f: &ir::NodeGraph,
        users: &Users,
        pi: usize,
        oi: usize,
        bindings: &Bindings,
    ) -> Vec<Bindings> {
        // Prune: must have enough operands left to match remaining non-ellipsis
        // pattern.
        let remaining_non_ellipsis = non_ellipsis_count(&pattern[pi..]);
        let remaining_operands = operands.len().saturating_sub(oi);
        if remaining_non_ellipsis > remaining_operands {
            return vec![];
        }

        if pi == pattern.len() {
            return if oi == operands.len() {
                vec![bindings.clone()]
            } else {
                vec![]
            };
        }

        match &pattern[pi] {
            QueryExpr::Ellipsis => {
                // Match any number of operands (including zero).
                let mut out = Vec::new();
                for k in oi..=operands.len() {
                    out.extend(go(pattern, operands, f, users, pi + 1, k, bindings));
                }
                out
            }
            other => {
                if oi >= operands.len() {
                    return vec![];
                }
                let mut out = Vec::new();
                let bs = match_solutions(other, f, users, operands[oi], bindings);
                for b in bs {
                    out.extend(go(pattern, operands, f, users, pi + 1, oi + 1, &b));
                }
                out
            }
        }
    }

    go(pattern, operands, f, users, 0, 0, bindings)
}

/// Checks whether the node payload satisfies a matcher kind.
fn matches_kind(kind: &MatcherKind, payload: &ir::NodePayload) -> bool {
    match kind {
        MatcherKind::AnyCmp => match payload {
            ir::NodePayload::Binop(op, _, _) => matches!(
                op,
                ir::Binop::Eq
                    | ir::Binop::Ne
                    | ir::Binop::Uge
                    | ir::Binop::Ugt
                    | ir::Binop::Ult
                    | ir::Binop::Ule
                    | ir::Binop::Sgt
                    | ir::Binop::Sge
                    | ir::Binop::Slt
                    | ir::Binop::Sle
            ),
            _ => false,
        },
        MatcherKind::AnyMul => match payload {
            ir::NodePayload::Binop(op, _, _) => matches!(
                op,
                ir::Binop::Umul | ir::Binop::Smul | ir::Binop::Umulp | ir::Binop::Smulp
            ),
            _ => false,
        },
        MatcherKind::Users => false,
        MatcherKind::Width => false,
        MatcherKind::AllOnes => false,
        MatcherKind::MaskLow => false,
        MatcherKind::Msb => matches!(payload, ir::NodePayload::BitSlice { .. }),
        MatcherKind::OpName(opname) => payload.get_operator() == opname,
        MatcherKind::Literal { .. } => matches!(payload, ir::NodePayload::Literal(_)),
    }
}

fn matches_msb_slice(f: &ir::NodeGraph, payload: &ir::NodePayload) -> bool {
    match payload {
        ir::NodePayload::BitSlice { arg, start, width } => {
            if *width != 1 {
                return false;
            }
            let arg_bits = f.get_node(*arg).ty.bit_count();
            if arg_bits == 0 {
                return false;
            }
            *start == arg_bits - 1
        }
        _ => false,
    }
}

fn match_named_args_solutions(
    named_args: &[NamedArg],
    payload: &ir::NodePayload,
    f: &ir::NodeGraph,
    users: &Users,
    node_ref: ir::NodeRef,
    bindings: &Bindings,
) -> Vec<Bindings> {
    if named_args.is_empty() {
        return vec![bindings.clone()];
    }
    let mut partials = vec![bindings.clone()];
    for arg in named_args {
        let mut next = Vec::new();
        for b in &partials {
            let mut matched = Vec::new();
            if arg.name.as_str() == "name" {
                let node_name = f.get_node(node_ref).name.as_deref();
                match &arg.value {
                    NamedArgValue::Any => {
                        if node_name.is_some() {
                            matched.push(b.clone());
                        }
                    }
                    NamedArgValue::String(expected) => {
                        if node_name == Some(expected.as_str()) {
                            matched.push(b.clone());
                        }
                    }
                    _ => {}
                }
                next.extend(matched);
                continue;
            }
            if let Some(actual) = numeric_named_arg_value(payload, arg.name.as_str()) {
                matched = match_numeric_named_arg(&arg.value, actual, f, b);
                next.extend(matched);
                continue;
            }
            match payload {
                ir::NodePayload::RegisterRead { register }
                | ir::NodePayload::RegisterWrite { register, .. }
                    if arg.name.as_str() == "register" =>
                {
                    match &arg.value {
                        NamedArgValue::Any => matched.push(b.clone()),
                        NamedArgValue::String(expected) => {
                            if register == expected {
                                matched.push(b.clone());
                            }
                        }
                        _ => {}
                    }
                }
                ir::NodePayload::OneHot { lsb_prio, .. } => {
                    if arg.name.as_str() != "lsb_prio" {
                        continue;
                    }
                    match &arg.value {
                        NamedArgValue::Bool(v) => {
                            if *v == *lsb_prio {
                                matched.push(b.clone());
                            }
                        }
                        NamedArgValue::Any => matched.push(b.clone()),
                        _ => {}
                    }
                }
                ir::NodePayload::PrioritySel {
                    selector,
                    cases,
                    default,
                } => {
                    matched = match_select_named_arg(arg, *selector, cases, default, f, users, b);
                }
                ir::NodePayload::Sel {
                    selector,
                    cases,
                    default,
                } => {
                    matched = match_select_named_arg(arg, *selector, cases, default, f, users, b);
                }
                ir::NodePayload::OneHotSel { selector, cases } => {
                    matched = match_select_named_arg(arg, *selector, cases, &None, f, users, b);
                }
                _ => {}
            }
            next.extend(matched);
        }
        if next.is_empty() {
            return vec![];
        }
        partials = next;
    }
    partials
}

fn match_numeric_named_arg(
    value: &NamedArgValue,
    actual: usize,
    f: &ir::NodeGraph,
    bindings: &Bindings,
) -> Vec<Bindings> {
    match value {
        NamedArgValue::Numeric(NumericPattern::Any) => vec![bindings.clone()],
        NamedArgValue::Numeric(NumericPattern::Exact(expected)) => {
            if *expected == actual {
                vec![bindings.clone()]
            } else {
                vec![]
            }
        }
        NamedArgValue::Numeric(NumericPattern::Capture(name)) => match bindings.get(name) {
            Some(Binding::NumericValue(existing)) if *existing == actual => {
                vec![bindings.clone()]
            }
            Some(_) => vec![],
            None => {
                let mut out = bindings.clone();
                out.insert(name.clone(), Binding::NumericValue(actual));
                vec![out]
            }
        },
        NamedArgValue::Numeric(NumericPattern::Expr(expr)) => {
            if eval_numeric_expr(expr, f, bindings) == Some(actual) {
                vec![bindings.clone()]
            } else {
                vec![]
            }
        }
        NamedArgValue::Any
        | NamedArgValue::Bool(_)
        | NamedArgValue::Number(_)
        | NamedArgValue::String(_)
        | NamedArgValue::Expr(_)
        | NamedArgValue::DefaultOption(_)
        | NamedArgValue::ExprList(_) => vec![],
    }
}

fn numeric_named_arg_value(payload: &ir::NodePayload, name: &str) -> Option<usize> {
    match (payload, name) {
        (ir::NodePayload::BitSlice { start, .. }, "start") => Some(*start),
        (ir::NodePayload::BitSlice { width, .. }, "width") => Some(*width),
        (ir::NodePayload::DynamicBitSlice { width, .. }, "width") => Some(*width),
        (ir::NodePayload::ArraySlice { width, .. }, "width") => Some(*width),
        (ir::NodePayload::TupleIndex { index, .. }, "index") => Some(*index),
        (ir::NodePayload::SignExt { new_bit_count, .. }, "new_bit_count") => Some(*new_bit_count),
        (ir::NodePayload::ZeroExt { new_bit_count, .. }, "new_bit_count") => Some(*new_bit_count),
        (ir::NodePayload::Decode { width, .. }, "width") => Some(*width),
        _ => None,
    }
}

fn is_numeric_named_arg_name(name: &str) -> bool {
    matches!(name, "start" | "width" | "new_bit_count" | "index")
}

fn match_select_named_arg(
    arg: &NamedArg,
    selector: ir::NodeRef,
    cases: &[ir::NodeRef],
    default: &Option<ir::NodeRef>,
    f: &ir::NodeGraph,
    users: &Users,
    bindings: &Bindings,
) -> Vec<Bindings> {
    match arg.name.as_str() {
        "selector" => match &arg.value {
            NamedArgValue::Any => vec![bindings.clone()],
            NamedArgValue::Expr(expr) => match_solutions(expr, f, users, selector, bindings),
            _ => vec![],
        },
        "cases" => match &arg.value {
            NamedArgValue::Any => vec![bindings.clone()],
            NamedArgValue::Expr(expr) => {
                match_args_solutions(&[expr.clone()], cases, f, users, bindings)
            }
            NamedArgValue::ExprList(exprs) => {
                if exprs.iter().any(|e| matches!(e, QueryExpr::Ellipsis)) {
                    match_args_solutions(exprs, cases, f, users, bindings)
                } else {
                    if exprs.len() != cases.len() {
                        return vec![];
                    }
                    match_args_solutions(exprs, cases, f, users, bindings)
                }
            }
            _ => vec![],
        },
        "default" => match &arg.value {
            NamedArgValue::DefaultOption(DefaultOptionPattern::Any) => vec![bindings.clone()],
            NamedArgValue::DefaultOption(DefaultOptionPattern::None) => {
                if default.is_none() {
                    vec![bindings.clone()]
                } else {
                    vec![]
                }
            }
            NamedArgValue::DefaultOption(DefaultOptionPattern::Some(expr)) => match default {
                Some(node_ref) => match_solutions(expr, f, users, *node_ref, bindings),
                None => vec![],
            },
            NamedArgValue::Any => vec![bindings.clone()],
            NamedArgValue::Expr(expr) => match default {
                Some(node_ref) => match_solutions(expr, f, users, *node_ref, bindings),
                None => vec![],
            },
            _ => vec![],
        },
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir;
    use xlsynth_pir::ir_parser::Parser;

    fn node_ref_by_textual_id(f: &ir::NodeGraph, id: &str) -> ir::NodeRef {
        f.nodes
            .iter()
            .enumerate()
            .find_map(|(index, _node)| {
                let node_ref = ir::NodeRef { index };
                (ir::node_textual_id(f, node_ref) == id).then_some(node_ref)
            })
            .unwrap_or_else(|| panic!("missing node with textual id {id}"))
    }

    #[test]
    fn parse_basic_query() {
        let query = parse_query("$anycmp($anymul[1u](x, y), _)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(matcher.kind, MatcherKind::AnyCmp);
        assert_eq!(matcher.args.len(), 2);
        assert!(matcher.named_args.is_empty());
    }

    #[test]
    fn parse_users_query() {
        let query = parse_query("$users(encode(one_hot(x)))").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(matcher.kind, MatcherKind::Users);
        assert_eq!(matcher.args.len(), 1);
    }

    #[test]
    fn parse_rejects_ellipsis_outside_operator_args() {
        // `...` cannot stand alone.
        assert!(parse_query("...").is_err());

        // `...` in non-operator matchers should be rejected (would otherwise
        // silently match nothing).
        assert!(parse_query("$users(...)").is_err());
        assert!(parse_query("literal(...)").is_err());

        // `...` in non-list named args should be rejected.
        assert!(parse_query("sel(selector=...)").is_err());
    }

    #[test]
    fn parse_allows_ellipsis_in_select_cases_list() {
        // `cases=[...]` is explicitly a variable-arity operand list.
        parse_query("sel(selector=s, cases=[...])").unwrap();
        parse_query("priority_sel(selector=s, cases=[..., a, ...], default=d)").unwrap();
    }

    /// Verifies the parser accepts concrete operator matchers like
    /// `sub(add(...), ...)` as well as literal matchers with value binders
    /// like `literal(L)`.
    #[test]
    fn parse_operator_and_literal_query() {
        let query = parse_query("sub(add(x, literal(L)), literal(L))").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(matcher.kind, MatcherKind::OpName("sub".to_string()));
        assert_eq!(matcher.args.len(), 2);
        assert!(matcher.named_args.is_empty());
    }

    #[test]
    fn parse_commutative_operator_matchers() {
        for op in ["smulp", "umulp", "nand", "nor"] {
            parse_query(&format!("{op}[comm](x, y)")).unwrap();
        }

        let query = parse_query("eq[comm](x, y)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(matcher.kind, MatcherKind::OpName("eq".to_string()));
        assert_eq!(
            matcher.operand_match_mode,
            OperandMatchMode::CommutativeBinary
        );
        assert_eq!(matcher.user_count, None);
        assert_eq!(matcher.args.len(), 2);

        let query = parse_query("add[comm][1u](x, y)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(
            matcher.operand_match_mode,
            OperandMatchMode::CommutativeBinary
        );
        assert_eq!(matcher.user_count, Some(1));

        let query = parse_query("add[1u][comm](x, y)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(
            matcher.operand_match_mode,
            OperandMatchMode::CommutativeBinary
        );
        assert_eq!(matcher.user_count, Some(1));
    }

    #[test]
    fn parse_rejects_unsupported_commutative_matchers() {
        for query in [
            "sub[comm](x, y)",
            "$anycmp[comm](x, y)",
            "add[comm](x, y, z)",
            "or[comm](..., x)",
        ] {
            assert!(
                parse_query(query).is_err(),
                "query should be rejected: {query}"
            );
        }
    }

    #[test]
    fn parse_priority_sel_with_cases_named_args() {
        let query = parse_query("priority_sel(selector=s, cases=[a, b], default=d)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        assert_eq!(
            matcher.kind,
            MatcherKind::OpName("priority_sel".to_string())
        );
        assert_eq!(matcher.named_args.len(), 3);
        assert_eq!(matcher.named_args[0].name, "selector");
        assert_eq!(matcher.named_args[1].name, "cases");
        assert_eq!(matcher.named_args[2].name, "default");
        match &matcher.named_args[1].value {
            NamedArgValue::ExprList(exprs) => assert_eq!(exprs.len(), 2),
            other => panic!("expected cases list, got {:?}", other),
        }
    }

    #[test]
    fn parse_select_default_option_patterns() {
        let cases = [
            ("sel(default=_)", DefaultOptionPattern::Any),
            ("sel(default=None)", DefaultOptionPattern::None),
            (
                "sel(default=Some(_))",
                DefaultOptionPattern::Some(Box::new(QueryExpr::Placeholder(PlaceholderExpr {
                    name: "_".to_string(),
                    ty: None,
                }))),
            ),
            (
                "sel(default=Some(d))",
                DefaultOptionPattern::Some(Box::new(QueryExpr::Placeholder(PlaceholderExpr {
                    name: "d".to_string(),
                    ty: None,
                }))),
            ),
            (
                "sel(default=d)",
                DefaultOptionPattern::Some(Box::new(QueryExpr::Placeholder(PlaceholderExpr {
                    name: "d".to_string(),
                    ty: None,
                }))),
            ),
        ];

        for (query_text, expected) in cases {
            let query = parse_query(query_text).unwrap();
            let QueryExpr::Matcher(matcher) = query else {
                panic!("expected matcher");
            };
            assert_eq!(matcher.named_args.len(), 1);
            assert_eq!(matcher.named_args[0].name, "default");
            assert_eq!(
                matcher.named_args[0].value,
                NamedArgValue::DefaultOption(expected),
                "query {query_text}"
            );
        }
    }

    #[test]
    fn parse_named_arg_true_is_expr_outside_lsb_prio() {
        let query = parse_query("priority_sel(selector=true, cases=[a], default=d)").unwrap();
        let QueryExpr::Matcher(matcher) = query else {
            panic!("expected matcher");
        };
        match &matcher.named_args[0].value {
            NamedArgValue::Expr(QueryExpr::Placeholder(p)) => assert_eq!(p.name, "true"),
            other => panic!("expected selector expr placeholder, got {:?}", other),
        }
    }

    #[test]
    fn parse_rejects_wrong_arity_for_literal_matcher() {
        let err = parse_query("literal()").unwrap_err();
        assert!(
            err.contains("literal expects 1 argument"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn parse_rejects_wildcard_inside_width_matcher() {
        let err = parse_query("bit_slice(x, start=0, width=$width(_))").unwrap_err();
        assert_eq!(
            err,
            "$width(_) is not supported because '_' does not create a binding"
        );
    }

    #[test]
    fn parse_accepts_numeric_bindings_for_supported_named_args() {
        for query in [
            "bit_slice(x, start=$num(s), width=$num(w))",
            "dynamic_bit_slice(x, s, width=$num(w))",
            "array_slice(a, s, width=$num(w))",
            "tuple_index(t, index=$num(i))",
            "sign_ext(x, new_bit_count=$num(n))",
            "zero_ext(x, new_bit_count=$num(n))",
            "decode(x, width=$num(w))",
        ] {
            parse_query(query).unwrap_or_else(|err| panic!("query should parse: {query}: {err}"));
        }
    }

    #[test]
    fn parse_rejects_wildcard_inside_num_matcher() {
        let err = parse_query("bit_slice(x, start=$num(_), width=1)").unwrap_err();
        assert!(
            err.contains("$num(_) is not supported"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn parse_rejects_numeric_binding_arithmetic_in_match_patterns() {
        let err = parse_query("bit_slice(x, start=$num(s)+1, width=1)").unwrap_err();
        assert_eq!(
            err,
            "$num(...) is only valid as a standalone numeric named-arg binding"
        );
    }

    #[test]
    fn validate_rejects_direct_ast_non_numeric_value_for_numeric_named_arg() {
        let query = QueryExpr::Matcher(MatcherExpr {
            kind: MatcherKind::OpName("bit_slice".to_string()),
            user_count: None,
            operand_match_mode: OperandMatchMode::Ordered,
            args: vec![QueryExpr::Placeholder(PlaceholderExpr {
                name: "_".to_string(),
                ty: None,
            })],
            named_args: vec![NamedArg {
                name: "width".to_string(),
                value: NamedArgValue::Number(1),
            }],
        });

        assert_eq!(
            validate_query(&query).unwrap_err(),
            "numeric named arg 'width' must use a numeric pattern"
        );
    }

    #[test]
    fn parse_rejects_wrong_arity_for_all_ones_matcher() {
        let err = parse_query("$all_ones(x)").unwrap_err();
        assert!(
            err.contains("expects 0 arguments"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn parse_rejects_non_numeric_mask_low_arg() {
        let err = parse_query("$mask_low(x)").unwrap_err();
        assert!(
            err.contains("numeric expression"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn find_matches_one_hot_with_wildcard_lsb_prio_named_arg() {
        let pkg_text = r#"package test

fn main(x: bits[4] id=1) -> bits[5] {
  oh_t: bits[5] = one_hot(x, lsb_prio=true, id=2)
  oh_f: bits[5] = one_hot(x, lsb_prio=false, id=3)
  ret out: bits[5] = xor(oh_t, oh_f, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("one_hot(x, lsb_prio=_)").unwrap();
        let matches = find_matching_nodes(f, &query);
        let mut ids: Vec<String> = matches
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["oh_f", "oh_t"]);
    }

    #[test]
    fn find_matches_with_name_named_arg() {
        let pkg_text = r#"package test

fn main(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  foo: bits[1] = and(x, y, id=3)
  bar: bits[1] = or(x, y, id=4)
  ret out: bits[1] = xor(foo, bar, id=5)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("and(name=\"foo\", _, _)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "foo");
    }

    #[test]
    fn matches_node_checks_single_node() {
        let pkg_text = r#"package test

fn main(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  foo: bits[1] = and(x, y, id=3)
  ret out: bits[1] = or(x, y, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let foo_ref = f
            .nodes
            .iter()
            .enumerate()
            .find(|(_, node)| node.name.as_deref() == Some("foo"))
            .map(|(idx, _)| ir::NodeRef { index: idx })
            .expect("foo node");

        let query = parse_query("and(name=\"foo\", _, _)").unwrap();
        assert!(matches_node(f, &query, foo_ref));

        let out_ref = f.ret_node_ref.expect("return node");
        assert!(!matches_node(f, &query, out_ref));
    }

    #[test]
    fn find_matches_register_read_write_name_named_arg() {
        let pkg_text = r#"package test

block top(clk: clock, x: bits[1], y: bits[1]) {
  reg r(bits[1])
  x: bits[1] = input_port(name=x, id=1)
  r_q: bits[1] = register_read(register=r, id=2)
  r_d: () = register_write(x, register=r, id=3)
  y: () = output_port(r_q, name=y, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_block("top").unwrap();

        let read_query = parse_query("register_read(name=\"r_q\")").unwrap();
        let read_matches = find_matching_nodes(f, &read_query);
        assert_eq!(read_matches.len(), 1);
        assert_eq!(ir::node_textual_id(&f, read_matches[0]), "r_q");

        let write_query = parse_query("register_write(name=\"r_d\")").unwrap();
        let write_matches = find_matching_nodes(f, &write_query);
        assert_eq!(write_matches.len(), 1);
        assert_eq!(ir::node_textual_id(&f, write_matches[0]), "r_d");

        let read_reg_query = parse_query("register_read(register=\"r\")").unwrap();
        let read_reg_matches = find_matching_nodes(f, &read_reg_query);
        assert_eq!(read_reg_matches.len(), 1);
        assert_eq!(ir::node_textual_id(&f, read_reg_matches[0]), "r_q");

        let write_reg_query = parse_query("register_write(register=\"r\")").unwrap();
        let write_reg_matches = find_matching_nodes(f, &write_reg_query);
        assert_eq!(write_reg_matches.len(), 1);
        assert_eq!(ir::node_textual_id(&f, write_reg_matches[0]), "r_d");
    }

    #[test]
    fn find_matches_with_user_constraint() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1, y: bits[8] id=2) -> bits[1] {
  m: bits[8] = umul(x, y, id=3)
  ret cmp: bits[1] = eq(m, x, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");
        let query = parse_query("$anycmp($anymul[1u](x, y), _)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "cmp");
    }

    /// Verifies `literal(L)` binds literal *values* (not node identity), so two
    /// distinct literal nodes with the same value can satisfy a shared binder.
    #[test]
    fn find_matches_with_literal_value_binding() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[8] {
  literal.2: bits[8] = literal(value=5, id=2)
  literal.3: bits[8] = literal(value=5, id=3)
  add.4: bits[8] = add(x, literal.2, id=4)
  ret out: bits[8] = sub(add.4, literal.3, id=5)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");
        let query = parse_query("sub(add(x, literal(L)), literal(L))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "out");
    }

    #[test]
    fn find_matches_one_hot_encode_zero_pattern() {
        let pkg_text = r#"package test

fn main(x: bits[4] id=1) -> bits[1] {
  rev: bits[4] = reverse(x, id=2)
  oh: bits[5] = one_hot(rev, lsb_prio=true, id=3)
  enc: bits[3] = encode(oh, id=4)
  zero: bits[3] = literal(value=0, id=5)
  ret out: bits[1] = eq(enc, zero, id=6)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");
        let query =
            parse_query("eq(encode(one_hot(reverse(x), lsb_prio=true)), literal(0))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "out");
    }

    /// Verifies `literal[pow2](L)` enforces a strict power-of-two constraint:
    /// exactly one bit set (so `0` does not match).
    #[test]
    fn find_matches_anycmp_with_literal_pow2_predicate() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[1] {
  pow2: bits[8] = literal(value=8, id=2)
  non: bits[8] = literal(value=6, id=3)
  cmp_pow2: bits[1] = eq(x, pow2, id=4)
  ret cmp_non: bits[1] = eq(x, non, id=5)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");
        let query = parse_query("$anycmp(x, literal[pow2](L))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "cmp_pow2");
    }

    #[test]
    fn find_matches_commutative_binary_ops() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> (bits[1], bits[1], bits[8], bits[8]) {
  lit: bits[8] = literal(value=5, id=2)
  zero: bits[8] = literal(value=0, id=3)
  cmp_rhs: bits[1] = eq(x, lit, id=4)
  cmp_lhs: bits[1] = eq(lit, x, id=5)
  add_rhs: bits[8] = add(x, zero, id=6)
  add_lhs: bits[8] = add(zero, x, id=7)
  ret out: (bits[1], bits[1], bits[8], bits[8]) = tuple(cmp_rhs, cmp_lhs, add_rhs, add_lhs, id=8)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let ids_for_query = |query_text: &str| -> Vec<String> {
            let query = parse_query(query_text).unwrap();
            let mut ids: Vec<String> = find_matching_nodes(f, &query)
                .into_iter()
                .map(|node_ref| ir::node_textual_id(f, node_ref))
                .collect();
            ids.sort();
            ids
        };

        assert_eq!(
            ids_for_query("eq[comm](x, literal(C))"),
            vec!["cmp_lhs", "cmp_rhs"]
        );
        assert_eq!(
            ids_for_query("add[comm](x, literal(0))"),
            vec!["add_lhs", "add_rhs"]
        );
        assert_eq!(ids_for_query("eq(x, literal(C))"), vec!["cmp_rhs"]);

        let users = xlsynth_pir::ir_utils::compute_users(f);
        let query = parse_query("eq[comm](x, literal(C))").unwrap();
        let cmp_lhs = node_ref_by_textual_id(f, "cmp_lhs");
        let x = node_ref_by_textual_id(f, "x");
        let bindings = find_root_query_bindings(&query, f, &users, cmp_lhs);
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].get("x"), Some(&Binding::Node(x)));
        assert!(matches!(
            bindings[0].get("C"),
            Some(Binding::LiteralValue { .. })
        ));
    }

    #[test]
    fn find_matches_commutative_binary_backtracks_bindings() {
        let pkg_text = r#"package test

fn main(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  cmp: bits[1] = eq(a, b, id=3)
  ret out: bits[1] = and(cmp, b, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("and(eq[comm](x, y), x)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        assert_eq!(ir::node_textual_id(f, matches[0]), "out");
    }

    #[test]
    fn find_matches_anycmp_priority_sel() {
        let pkg_text = r#"package test

fn main(sel: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3, d: bits[8] id=4) -> bits[1] {
  prio: bits[8] = priority_sel(sel, cases=[a, b], default=d, id=5)
  ret out: bits[1] = eq(prio, a, id=6)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("$anycmp(priority_sel(), _)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "out");
    }

    #[test]
    fn find_matches_priority_sel_with_numeric_named_args() {
        let pkg_text = r#"package test

fn main(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  sel_lit: bits[2] = literal(value=1, id=3)
  def_lit: bits[8] = literal(value=0, id=4)
  prio: bits[8] = priority_sel(sel_lit, cases=[a, b], default=def_lit, id=5)
  ret out: bits[8] = identity(prio, id=6)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("priority_sel(selector=1, cases=[_, _], default=0)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "prio");
    }

    #[test]
    fn find_matches_select_like_default_option_patterns() {
        let pkg_text = r#"package test

fn main(sel1: bits[1] id=1, sel2: bits[2] id=2, x: bits[8] id=3, y: bits[8] id=4, d: bits[8] id=5) -> (bits[8], bits[8], bits[8], bits[8]) {
  s_none: bits[8] = sel(sel1, cases=[x, y], id=6)
  s_some: bits[8] = sel(sel2, cases=[x, y], default=d, id=7)
  p_some: bits[8] = priority_sel(sel2, cases=[x, y], default=d, id=8)
  oh: bits[8] = one_hot_sel(sel2, cases=[x, y], id=10)
  ret out: (bits[8], bits[8], bits[8], bits[8]) = tuple(s_none, s_some, p_some, oh, id=11)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let ids_for_query = |query_text: &str| -> Vec<String> {
            let query = parse_query(query_text).unwrap();
            let mut ids: Vec<String> = find_matching_nodes(f, &query)
                .into_iter()
                .map(|node_ref| ir::node_textual_id(f, node_ref))
                .collect();
            ids.sort();
            ids
        };

        assert_eq!(
            ids_for_query("sel(default=_)"),
            vec!["s_none".to_string(), "s_some".to_string()]
        );
        assert_eq!(ids_for_query("sel(default=None)"), vec!["s_none"]);
        assert_eq!(ids_for_query("sel(default=Some(_))"), vec!["s_some"]);
        assert_eq!(ids_for_query("sel(default=d)"), vec!["s_some"]);
        assert_eq!(ids_for_query("priority_sel(default=_)"), vec!["p_some"]);
        assert_eq!(
            ids_for_query("priority_sel(default=Some(_))"),
            vec!["p_some"]
        );
        assert!(ids_for_query("priority_sel(default=None)").is_empty());
        assert_eq!(ids_for_query("one_hot_sel(default=_)"), vec!["oh"]);
        assert_eq!(ids_for_query("one_hot_sel(default=None)"), vec!["oh"]);
        assert!(ids_for_query("one_hot_sel(default=Some(_))").is_empty());

        let query = parse_query("sel(default=Some(d))").unwrap();
        let users = xlsynth_pir::ir_utils::compute_users(f);
        let s_some = node_ref_by_textual_id(f, "s_some");
        let d = node_ref_by_textual_id(f, "d");
        let bindings = find_root_query_bindings(&query, f, &users, s_some);
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].get("d"), Some(&Binding::Node(d)));
    }

    #[test]
    fn find_matches_priority_sel_requires_case_count() {
        let pkg_text = r#"package test

fn main(sel: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3, d: bits[8] id=4) -> bits[8] {
  prio: bits[8] = priority_sel(sel, cases=[a, b], default=d, id=5)
  ret out: bits[8] = identity(prio, id=6)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("priority_sel(cases=[])").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert!(matches.is_empty());

        let query = parse_query("priority_sel(cases=[a])").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert!(matches.is_empty());
    }

    #[test]
    fn single_arg_matcher_backtracks_shared_placeholder() {
        let pkg_text = r#"package test

fn main(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  c: bits[1] = eq(a, b, id=3)
  ret m: bits[1] = umul(c, b, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        // This should match `m` by binding `x` to `b` (not greedily to `a`).
        let query = parse_query("$anymul($anycmp(_, x), x)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "m");
    }

    #[test]
    fn wildcard_placeholder_underscore_matches_without_binding() {
        let pkg_text = r#"package test

fn main(a: bits[8] id=1, b: bits[8] id=2) -> bits[1] {
  ret c: bits[1] = eq(a, b, id=3)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("$anycmp(a, _)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "c");
    }

    #[test]
    fn find_matches_msb_shorthand() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[1] {
  neg.2: bits[8] = neg(x, id=2)
  ret msb: bits[1] = bit_slice(neg.2, start=7, width=1, id=3)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("msb(neg(x))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "msb");
    }

    #[test]
    fn find_matches_gate_operator() {
        let pkg_text = r#"package test

fn main(pred: bits[1] id=1, x: bits[8] id=2) -> bits[8] {
  gated: bits[8] = gate(pred, x, id=3)
  ret out: bits[8] = add(gated, x, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("gate(pred, x)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "gated");
    }

    #[test]
    fn find_matches_bit_slice_with_width_named_arg() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[3] {
  slice1: bits[1] = bit_slice(x, start=3, width=1, id=2)
  slice2: bits[2] = bit_slice(x, start=4, width=2, id=3)
  ret out: bits[3] = concat(slice2, slice1, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("bit_slice(x, width=1)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "slice1");
    }

    #[test]
    fn find_matches_bit_slice_with_width_wildcard() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[3] {
  slice1: bits[1] = bit_slice(x, start=3, width=1, id=2)
  slice2: bits[2] = bit_slice(x, start=4, width=2, id=3)
  ret out: bits[3] = concat(slice2, slice1, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("bit_slice(x, width=_)").unwrap();
        let matches = find_matching_nodes(f, &query);
        let mut ids: Vec<String> = matches
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["slice1", "slice2"]);
    }

    #[test]
    fn find_matches_sel_with_cases_ellipsis_named_arg() {
        let pkg_text = r#"package test

fn main(s: bits[1] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  ret out: bits[8] = sel(s, cases=[a, b], id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        // Should match regardless of the number of cases.
        let query = parse_query("sel(selector=s, cases=[...])").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "out");
    }

    #[test]
    fn find_matches_bit_slice_with_start_and_width_named_args() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[1] {
  slice0: bits[1] = bit_slice(x, start=0, width=1, id=2)
  ret slice3: bits[1] = bit_slice(x, start=3, width=1, id=3)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("bit_slice(x, start=3, width=1)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "slice3");
    }

    #[test]
    fn find_matches_bit_slice_with_start_width_matcher() {
        let pkg_text = r#"package test

fn main(t: bits[8] id=1) -> bits[1] {
  z: bits[1] = literal(value=0, id=2)
  widened: bits[9] = concat(z, t, id=3)
  ret slice: bits[1] = bit_slice(widened, start=8, width=1, id=4)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        // Match the carry bit by requiring start == $width(t), i.e. 8 for
        // bits[8].
        let query = parse_query("bit_slice(concat(_, t), start=$width(t), width=1)").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "slice");
    }

    #[test]
    fn find_matches_repeated_numeric_binding() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> (bits[2], bits[2]) {
  inner_same: bits[5] = bit_slice(x, start=2, width=5, id=2)
  same: bits[2] = bit_slice(inner_same, start=2, width=2, id=3)
  inner_diff: bits[5] = bit_slice(x, start=1, width=5, id=4)
  diff: bits[2] = bit_slice(inner_diff, start=2, width=2, id=5)
  ret out: (bits[2], bits[2]) = tuple(same, diff, id=6)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query =
            parse_query("bit_slice(bit_slice(x, start=$num(s), width=_), start=$num(s), width=_)")
                .unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "same");
    }

    #[test]
    fn find_matches_numeric_bindings_for_all_supported_attr_families() {
        let pkg_text = r#"package test

fn main(
  x: bits[8] id=1,
  start: bits[3] id=2,
  arr: bits[4][4] id=3,
  tup: (bits[2], bits[3]) id=4,
  x4: bits[4] id=5,
  x2: bits[2] id=6
) -> (bits[3], bits[4][2], bits[3], bits[8], bits[8], bits[4]) {
  dyn: bits[3] = dynamic_bit_slice(x, start, width=3, id=7)
  arr_slice: bits[4][2] = array_slice(arr, start, width=2, id=8)
  idx: bits[3] = tuple_index(tup, index=1, id=9)
  sx: bits[8] = sign_ext(x4, new_bit_count=8, id=10)
  zx: bits[8] = zero_ext(x4, new_bit_count=8, id=11)
  dec: bits[4] = decode(x2, width=4, id=12)
  ret out: (bits[3], bits[4][2], bits[3], bits[8], bits[8], bits[4]) =
    tuple(dyn, arr_slice, idx, sx, zx, dec, id=13)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        for (query_text, expected_id) in [
            ("dynamic_bit_slice(_, _, width=$num(w))", "dyn"),
            ("array_slice(_, _, width=$num(w))", "arr_slice"),
            ("tuple_index(_, index=$num(i))", "idx"),
            ("sign_ext(_, new_bit_count=$num(n))", "sx"),
            ("zero_ext(_, new_bit_count=$num(n))", "zx"),
            ("decode(_, width=$num(w))", "dec"),
        ] {
            let query = parse_query(query_text).unwrap();
            let matches = find_matching_nodes(f, &query);
            assert_eq!(matches.len(), 1, "query should match once: {query_text}");
            assert_eq!(ir::node_textual_id(f, matches[0]), expected_id);
        }
    }

    #[test]
    fn numeric_named_arg_value_supports_all_rewrite_numeric_attrs() {
        let r0 = ir::NodeRef { index: 0 };
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::BitSlice {
                    arg: r0,
                    start: 3,
                    width: 5,
                },
                "start",
            ),
            Some(3)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::BitSlice {
                    arg: r0,
                    start: 3,
                    width: 5,
                },
                "width",
            ),
            Some(5)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::DynamicBitSlice {
                    arg: r0,
                    start: r0,
                    width: 7,
                },
                "width",
            ),
            Some(7)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::ArraySlice {
                    array: r0,
                    start: r0,
                    width: 2,
                },
                "width",
            ),
            Some(2)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::TupleIndex {
                    tuple: r0,
                    index: 1,
                },
                "index",
            ),
            Some(1)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::SignExt {
                    arg: r0,
                    new_bit_count: 9,
                },
                "new_bit_count",
            ),
            Some(9)
        );
        assert_eq!(
            numeric_named_arg_value(
                &ir::NodePayload::ZeroExt {
                    arg: r0,
                    new_bit_count: 10,
                },
                "new_bit_count",
            ),
            Some(10)
        );
        assert_eq!(
            numeric_named_arg_value(&ir::NodePayload::Decode { arg: r0, width: 4 }, "width",),
            Some(4)
        );
    }

    #[test]
    fn find_matches_all_ones_literal() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[1] {
  ones: bits[8] = literal(value=255, id=2)
  zeros: bits[8] = literal(value=0, id=3)
  cmp1: bits[1] = eq(x, ones, id=4)
  ret cmp0: bits[1] = eq(x, zeros, id=5)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("eq(x, $all_ones())").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "cmp1");
    }

    #[test]
    fn find_matches_mask_low_literal() {
        let pkg_text = r#"package test

fn main(x: bits[8] id=1) -> bits[1] {
  mask4: bits[8] = literal(value=15, id=2)
  mask7: bits[8] = literal(value=127, id=3)
  cmp4: bits[1] = eq(x, mask4, id=4)
  ret cmp7: bits[1] = eq(x, mask7, id=5)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("eq(x, $mask_low(4))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "cmp4");

        let query = parse_query("eq(x, $mask_low($width(x)-1))").unwrap();
        let matches = find_matching_nodes(f, &query);
        assert_eq!(matches.len(), 1);
        let node_id = ir::node_textual_id(f, matches[0]);
        assert_eq!(node_id, "cmp7");
    }

    #[test]
    fn find_matches_users_of_encode_one_hot() {
        let pkg_text = r#"package test

fn main(x: bits[4] id=1) -> bits[1] {
  oh: bits[5] = one_hot(x, lsb_prio=true, id=2)
  enc: bits[3] = encode(oh, id=3)
  lit0: bits[3] = literal(value=0, id=4)
  lit1: bits[3] = literal(value=1, id=5)
  cmp0: bits[1] = eq(enc, lit0, id=6)
  cmp1: bits[1] = ne(enc, lit1, id=7)
  ret out: bits[1] = or(cmp0, cmp1, id=8)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        let query = parse_query("$users(encode(one_hot(x, lsb_prio=true)))").unwrap();
        let matches = find_matching_nodes(f, &query);
        let mut ids: Vec<String> = matches
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["cmp0", "cmp1"]);
    }

    #[test]
    fn parse_rejects_wrong_arity_for_binary_matchers() {
        let err = parse_query("$anycmp(x)").unwrap_err();
        assert!(
            err.contains("expects 2 arguments"),
            "unexpected error: {}",
            err
        );
        let err = parse_query("$anymul(x)").unwrap_err();
        assert!(
            err.contains("expects 2 arguments"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn parse_rejects_unicode_without_panicking() {
        // NOTE: This is intentionally a Unicode whitespace (NBSP). The parser
        // operates on byte offsets and should return an error, not panic due to
        // slicing at invalid UTF-8 boundaries.
        let query = format!("$anycmp({}x, _)", '\u{00A0}');
        let err = parse_query(&query).unwrap_err();
        assert!(
            err.contains("expected placeholder"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn find_matches_variadic_ellipsis_in_nary_ops() {
        let pkg_text = r#"package test

top fn f(a: bits[1] id=1, b: bits[1] id=2, c: bits[1] id=3) -> bits[1] {
  nor.4: bits[1] = nor(b, a, c, id=4)
  and.5: bits[1] = and(a, nor.4, id=5)
  nor.6: bits[1] = nor(a, b, c, id=6)
  and.7: bits[1] = and(a, nor.6, id=7)
  nor.8: bits[1] = nor(b, c, a, id=8)
  ret and.9: bits[1] = and(a, nor.8, id=9)
}
"#;
        let mut parser = Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().expect("parse package");
        let f = pkg.get_top_fn().expect("top function");

        // Contains `a` anywhere in the NOR operands.
        let q_contains = parse_query("and(a, nor(..., a, ...))").unwrap();
        let matches = find_matching_nodes(f, &q_contains);
        let mut ids: Vec<String> = matches
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["and.5", "and.7", "and.9"]);

        // `nor(a, ...)` means `a` is the first NOR operand (and the same `a` as
        // the other AND operand).
        let q_first = parse_query("and(a, nor(a, ...))").unwrap();
        let ids: Vec<String> = find_matching_nodes(f, &q_first)
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        assert_eq!(ids, vec!["and.7"]);

        // `nor(..., a)` means `a` is the last NOR operand (and the same `a` as
        // the other AND operand).
        let q_last = parse_query("and(a, nor(..., a))").unwrap();
        let ids: Vec<String> = find_matching_nodes(f, &q_last)
            .into_iter()
            .map(|node_ref| ir::node_textual_id(f, node_ref))
            .collect();
        assert_eq!(ids, vec!["and.9"]);
    }
}
