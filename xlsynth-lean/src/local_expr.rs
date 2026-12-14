// SPDX-License-Identifier: Apache-2.0

//! Lean expressions for local values in a PIR function or block graph.
//!
//! Function models use Lean's bit-vector operations and field notation. Block
//! models also have source-named binders, so the renderer spells library
//! operations explicitly using aliases supplied by the enclosing block file.

use std::fmt::Write as _;

use xlsynth_pir::ir::{Binop, NaryOp, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::{IrBits, IrFormatPreference, IrValue};

const VECTOR_LITERAL_LIMIT: usize = 64;

/// Append the full unsigned Lean numeral, including words wider than u64.
pub(crate) fn write_numeral(out: &mut String, bits: &IrBits) {
    out.push_str("0x");
    out.push_str(&bits.to_string_fmt(IrFormatPreference::PlainHex, false));
}

/// A Lean operand with the grouping needed for a projection or operator.
///
/// An expression substituted for a local binding needs parentheses when
/// used as an operand.
pub(crate) enum LeanOperand {
    Atom(String),
    Expression(String),
}

impl LeanOperand {
    pub(crate) fn into_argument(self) -> String {
        match self {
            Self::Atom(name) => name,
            Self::Expression(term) => format!("({term})"),
        }
    }
}

#[derive(Debug)]
pub(crate) enum RenderError<E> {
    Unsupported,
    Invalid(String),
    Operand(E),
}

/// Width-preserving unary functions that can also be passed to a shared
/// group. Use the exact heads of the ordinary notation so operator proofs
/// can find both fixed and varying occurrences.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) enum WordUnary {
    Neg,
    Not,
    Reverse,
}

impl WordUnary {
    /// Translate the operation even when the partitioner keeps it inline.
    /// The partitioner decides separately whether to share its definition.
    pub(crate) fn from_pir(op: Unop) -> Option<Self> {
        match op {
            Unop::Neg => Some(Self::Neg),
            Unop::Not => Some(Self::Not),
            Unop::Reverse => Some(Self::Reverse),
            Unop::Identity | Unop::OrReduce | Unop::AndReduce | Unop::XorReduce => None,
        }
    }

    pub(crate) fn function(self) -> &'static str {
        match self {
            Self::Neg => "_root_.Neg.neg",
            Self::Not => "_root_.Complement.complement",
            Self::Reverse => "_root_.BitVec.reverse",
        }
    }

    pub(crate) fn apply(self, arg: &str) -> String {
        match self {
            Self::Neg => format!("-{arg}"),
            Self::Not => format!("~~~{arg}"),
            Self::Reverse => format!("{arg}.reverse"),
        }
    }
}

pub(crate) fn bit_width(ty: &Type) -> Result<usize, String> {
    ty.checked_bit_count()
        .ok_or_else(|| format!("bit width overflows for {ty}"))
}

/// The lookup needs a fallback even when the cases cover every selector.
/// The planner must retain the same wire that the renderer reads.
pub(crate) fn select_fallback(default: Option<NodeRef>, cases: &[NodeRef]) -> Option<NodeRef> {
    default.or_else(|| cases.last().copied())
}

fn packed_instance_size(ty: &Type) -> usize {
    match ty {
        Type::Token | Type::Bits(_) => 1,
        Type::Tuple(fields) => {
            1 + fields
                .iter()
                .map(|t| 1 + packed_instance_size(t))
                .sum::<usize>()
        }
        Type::Array(a) => 1 + packed_instance_size(&a.element_type),
    }
}

/// Give the elaborator room for the deepest sequence of lets and for Packed
/// instances over nested products and vectors.
pub(crate) fn write_elaboration_limits<'a>(
    source: &mut String,
    graphs: impl IntoIterator<Item = &'a NodeGraph>,
) {
    write_body_elaboration_limits(source, graphs.into_iter().map(|g| (g, g.nodes.len())));
}

/// Size Lean's recursion and instance-search limits for the generated
/// definitions.
///
/// Pair each graph with a bound on the number of bindings Lean elaborates
/// together. The function exporter can split definitions or group local lets
/// into separate steps. Wide signatures and nested aggregate types can still
/// require higher limits.
pub(crate) fn write_body_elaboration_limits<'a>(
    source: &mut String,
    graphs: impl IntoIterator<Item = (&'a NodeGraph, usize)>,
) {
    let mut max_body = 0;
    let mut instance_size = 1;
    for (graph, body_size) in graphs {
        max_body = max_body.max(body_size);
        for n in &graph.nodes {
            instance_size = instance_size.max(packed_instance_size(&n.ty));
        }
    }
    let depth = max_body.max(instance_size);
    if depth >= 256 {
        writeln!(
            source,
            "set_option maxRecDepth {}\n",
            depth.saturating_mul(4).saturating_add(512)
        )
        .unwrap();
    }
    if instance_size >= 128 {
        writeln!(
            source,
            "set_option synthInstance.maxSize {}\n",
            instance_size.saturating_mul(2)
        )
        .unwrap();
    }
}

/// Preserve operand order while keeping the Lean expression depth logarithmic.
///
/// Each pair is parenthesized. Use an empty prefix and an infix separator for
/// operators, or a function name with trailing space and a space separator
/// for applications. An empty input produces no term.
pub(crate) fn balanced(operands: &[String], prefix: &str, separator: &str) -> String {
    fn emit(out: &mut String, operands: &[String], prefix: &str, separator: &str) {
        match operands {
            [] => {}
            [operand] => out.push_str(operand),
            _ => {
                let (left, right) = operands.split_at(operands.len() / 2);
                out.push('(');
                out.push_str(prefix);
                emit(out, left, prefix, separator);
                out.push_str(separator);
                emit(out, right, prefix, separator);
                out.push(')');
            }
        }
    }

    let mut expression = String::new();
    emit(&mut expression, operands, prefix, separator);
    expression
}

fn tuple(fields: &[String]) -> String {
    if fields.is_empty() {
        "()".into()
    } else {
        format!("({}, ())", fields.join(", "))
    }
}

/// Select the Lean library spellings available in the enclosing module.
#[derive(Clone, Copy)]
pub(crate) enum LocalRenderer {
    Function,
    Block,
}

const IR: &str = "_root_.XlsynthLean.IR";

impl LocalRenderer {
    /// Prefix library names in blocks, where fields can shadow later types.
    fn root(self) -> &'static str {
        match self {
            Self::Function => "",
            Self::Block => "L.",
        }
    }

    /// Render the physical PIR type, ending tuple products with Lean's unit
    /// type.
    pub(crate) fn lean_type(self, ty: &Type) -> String {
        let root = self.root();
        match ty {
            Type::Bits(w) => format!("{root}BitVec {w}"),
            Type::Array(a) => format!(
                "{root}Vector ({}) {}",
                self.lean_type(&a.element_type),
                a.element_count
            ),
            Type::Tuple(fields) if !fields.is_empty() => format!(
                "({} × {root}Unit)",
                fields
                    .iter()
                    .map(|t| self.lean_type(t))
                    .collect::<Vec<_>>()
                    .join(" × ")
            ),
            Type::Tuple(_) | Type::Token => format!("{root}Unit"),
        }
    }

    /// Render the given Lean element expressions in order as a fixed-length
    /// vector.
    ///
    /// `Array.toVector` avoids unfolding computed elements to prove a literal's
    /// size. Balanced appends with explicit lengths keep those proofs small.
    pub(crate) fn vector_literal(self, fields: &[String]) -> String {
        if fields.len() <= VECTOR_LITERAL_LIMIT {
            let fields = fields.join(", ");
            return match self {
                Self::Function => format!("#[{fields}].toVector"),
                Self::Block => format!("(L.Array.toVector #[{fields}])"),
            };
        }
        let (left, right) = fields.split_at(fields.len() / 2);
        // The explicit application requires a declaration name. A source
        // parameter named L could shadow an alias such as L.Vector.append.
        let append = match self {
            Self::Function => "Vector.append",
            Self::Block => "_root_.Vector.append",
        };
        format!(
            "(@{append} _ {} {} {} {})",
            left.len(),
            right.len(),
            self.vector_literal(left),
            self.vector_literal(right)
        )
    }

    /// Apply the checked width before a fixed numeral or a scalar parameter.
    pub(crate) fn bit_literal_prefix(self, out: &mut String, bits: &IrBits) {
        write!(out, "{}BitVec.ofNat {} ", self.root(), bits.get_bit_count()).unwrap();
    }

    /// Render literal bits at their declared width and preserve aggregate
    /// nesting.
    pub(crate) fn literal(self, value: &IrValue) -> String {
        let fields = |xs: &[IrValue]| xs.iter().map(|x| self.literal(x)).collect::<Vec<_>>();
        match value {
            IrValue::Bits(bits) => {
                let mut out = String::new();
                self.bit_literal_prefix(&mut out, bits);
                write_numeral(&mut out, bits);
                out
            }
            IrValue::Tuple(xs) => tuple(&fields(xs)),
            IrValue::Array(xs) => self.vector_literal(&fields(xs.elements())),
            IrValue::Token => "()".into(),
        }
    }

    /// Render register resets without expanding identical aggregate rows.
    /// Ordinary literals and nonuniform entries retain their element order.
    pub(crate) fn block_reset_literal(value: &IrValue) -> String {
        let fields = |xs: &[IrValue]| xs.iter().map(Self::block_reset_literal).collect::<Vec<_>>();
        match value {
            IrValue::Bits(_) | IrValue::Token => Self::Block.literal(value),
            IrValue::Tuple(xs) => tuple(&fields(xs)),
            IrValue::Array(xs) => {
                let rows = xs.elements();
                if let [row @ (IrValue::Array(_) | IrValue::Tuple(_)), rest @ ..] = rows
                    && !rest.is_empty()
                    && rest.iter().all(|other| other == row)
                {
                    let row = Self::block_reset_literal(row);
                    format!("(_root_.Vector.replicate {} ({row}))", rows.len())
                } else {
                    Self::Block.vector_literal(&fields(rows))
                }
            }
        }
    }

    /// Keep ordinary Lean syntax in public function models and name the library
    /// operations explicitly in block equations.
    fn infix(self, name: &str, symbol: &str, a: &str, b: &str) -> String {
        match self {
            Self::Function => format!("{a} {symbol} {b}"),
            Self::Block => format!("L.BitVec.{name} {a} {b}"),
        }
    }

    /// Render a bit-vector method whose receiver is its first explicit
    /// argument.
    fn method(self, name: &str, a: &str, b: &str) -> String {
        match self {
            Self::Function => format!("{a}.{name} {b}"),
            Self::Block => format!("L.BitVec.{name} {a} {b}"),
        }
    }

    /// Render a width-changing operation with the width first in the library
    /// call.
    fn resize(self, name: &str, w: usize, a: &str) -> String {
        match self {
            Self::Function => format!("{a}.{name} {w}"),
            Self::Block => format!("L.BitVec.{name} {w} {a}"),
        }
    }

    /// Complement all bits, preserving the operand's width.
    fn complement(self, a: &str) -> String {
        match self {
            Self::Function => WordUnary::Not.apply(a),
            Self::Block => format!("L.BitVec.not {a}"),
        }
    }

    /// A short function can still have thousands of cases in one select.
    /// Bound the depth of the literal Lean compiles for a local lookup.
    fn selection_cases(self, items: &[String]) -> String {
        const CHUNK_SIZE: usize = 32;
        let literal = |items: &[String]| format!("#[{}]", items.join(", "));
        match self {
            Self::Function if items.len() > CHUNK_SIZE => {
                let pieces = items.chunks(CHUNK_SIZE).map(literal).collect::<Vec<_>>();
                balanced(&pieces, "_root_.Array.append ", " ")
            }
            Self::Function | Self::Block => literal(items),
        }
    }

    /// Select an array element, using the fallback when the index is out of
    /// range.
    fn lookup(self, cases: &str, selector: &str, fallback: &str) -> String {
        let index = self.to_nat(selector);
        match self {
            Self::Function => format!("{cases}.getD {index} {fallback}"),
            Self::Block => format!("L.Array.getD {cases} {index} {fallback}"),
        }
    }

    /// Render an unsigned index, grouping the block call as a single argument.
    fn to_nat(self, a: &str) -> String {
        match self {
            Self::Function => format!("{a}.toNat"),
            Self::Block => format!("(L.BitVec.toNat {a})"),
        }
    }

    /// Clamp offsets to the width where all larger offsets have the same
    /// result.
    fn limited_offset(self, a: &str, w: usize) -> String {
        let offset = self.to_nat(a);
        match self {
            Self::Function => format!("(min {offset} {w})"),
            Self::Block => format!("(L.Nat.min {offset} {w})"),
        }
    }

    /// Render a binary node using its declared result width.
    ///
    /// Multiplication resizes both operands before the operation. Shifts cap
    /// the unsigned shift amount at that width.
    fn binary<E>(self, op: Binop, a: &str, b: &str, w: usize) -> Result<String, RenderError<E>> {
        let root = self.root();
        Ok(match op {
            // Explicit word operations avoid repeated operator resolution.
            Binop::Add => format!("{root}BitVec.add {a} {b}"),
            Binop::Sub => format!("{root}BitVec.sub {a} {b}"),
            Binop::Umul | Binop::Smul => {
                let resize = if op == Binop::Umul {
                    "setWidth"
                } else {
                    "signExtend"
                };
                let a = self.resize(resize, w, a);
                let b = self.resize(resize, w, b);
                match self {
                    Self::Function => format!("{a} * {b}"),
                    Self::Block => format!("L.BitVec.mul ({a}) ({b})"),
                }
            }
            Binop::Udiv => format!("{root}BitVec.smtUDiv {a} {b}"),
            Binop::Sdiv => format!("{IR}.sdiv {a} {b}"),
            Binop::Umod => format!("if {b} == 0 then 0 else {}", self.infix("umod", "%", a, b)),
            Binop::Smod => format!("if {b} == 0 then 0 else {}", self.method("srem", a, b)),
            Binop::Shll => self.infix("shiftLeft", "<<<", a, &self.limited_offset(b, w)),
            Binop::Shrl => self.infix("ushiftRight", ">>>", a, &self.limited_offset(b, w)),
            Binop::Shra => self.method("sshiftRight", a, &self.limited_offset(b, w)),
            Binop::Eq => format!("{root}BitVec.ofBool ({a} == {b})"),
            Binop::Ne => format!("{root}BitVec.ofBool ({a} != {b})"),
            Binop::Ult => format!("{root}BitVec.ofBool ({})", self.method("ult", a, b)),
            Binop::Ule => format!("{root}BitVec.ofBool ({})", self.method("ule", a, b)),
            Binop::Ugt => format!("{root}BitVec.ofBool ({})", self.method("ult", b, a)),
            Binop::Uge => format!("{root}BitVec.ofBool ({})", self.method("ule", b, a)),
            Binop::Slt => format!("{root}BitVec.ofBool ({})", self.method("slt", a, b)),
            Binop::Sle => format!("{root}BitVec.ofBool ({})", self.method("sle", a, b)),
            Binop::Sgt => format!("{root}BitVec.ofBool ({})", self.method("slt", b, a)),
            Binop::Sge => format!("{root}BitVec.ofBool ({})", self.method("sle", b, a)),
            Binop::Gate => {
                let default = match self {
                    Self::Function => "default",
                    Self::Block => "L.Inhabited.default",
                };
                format!("if {a} == 1 then {b} else {default}")
            }
            Binop::Smulp | Binop::Umulp => return Err(RenderError::Unsupported),
        })
    }

    /// Render a local node, resolving each operand through the caller.
    ///
    /// A partition may supply the complete selection table instead of the
    /// individual case wires. Only resolve those wires for a local table.
    /// An unsupported node may need graph-specific handling for bindings,
    /// effects or calls. Invalid payloads and operand errors carry separate
    /// diagnostics that the caller can report with source context.
    pub(crate) fn local_rhs<E>(
        self,
        graph: &NodeGraph,
        at: NodeRef,
        table: Option<String>,
        operand: impl Fn(NodeRef) -> Result<LeanOperand, E>,
    ) -> Result<String, RenderError<E>> {
        let n = graph.get_node(at);
        let name = |r| {
            operand(r)
                .map(LeanOperand::into_argument)
                .map_err(RenderError::Operand)
        };
        let names = |rs: &[NodeRef]| rs.iter().copied().map(name).collect::<Result<Vec<_>, _>>();
        let case_array = |rs: &[NodeRef]| match table {
            Some(array) => Ok(array),
            None => names(rs).map(|items| self.selection_cases(&items)),
        };
        let width = |ty: &Type| bit_width(ty).map_err(RenderError::Invalid);
        let root = self.root();
        Ok(match &n.payload {
            P::Literal(v) => self.literal(v),
            P::Tuple(rs) => tuple(&names(rs)?),
            P::Array(rs) => self.vector_literal(&names(rs)?),
            // Let proofs unfold Vector.append directly, without first
            // reducing the HAppend and Append instances behind ++.
            P::ArrayConcat(rs) => balanced(&names(rs)?, "_root_.Vector.append ", " "),
            P::TupleIndex { tuple, index } => format!("{}{}.1", name(*tuple)?, ".2".repeat(*index)),
            P::ArrayIndex { array, indices, .. } => {
                indices.iter().try_fold(name(*array)?, |base, i| {
                    Ok(format!(
                        "({IR}.arrayIndex {base} {})",
                        self.to_nat(&name(*i)?)
                    ))
                })?
            }
            P::ArrayUpdate {
                array,
                value,
                indices,
                ..
            } => {
                let value = name(*value)?;
                let Some((outer, inner)) = indices.split_first() else {
                    return Ok(value);
                };
                // Anonymous sections cannot shadow names in caller-supplied
                // operands.
                let mut update = format!("(fun _ => {value})");
                for index in inner.iter().rev() {
                    update = format!(
                        "({IR}.arrayModify · {} {update})",
                        self.to_nat(&name(*index)?)
                    );
                }
                format!(
                    "{IR}.arrayModify {} {} {update}",
                    name(*array)?,
                    self.to_nat(&name(*outer)?)
                )
            }
            P::ArraySlice {
                array,
                start,
                width,
            } => format!(
                "{IR}.arraySlice {width} {} {}",
                name(*array)?,
                self.to_nat(&name(*start)?)
            ),
            P::Binop(op, a, b) => self.binary(*op, &name(*a)?, &name(*b)?, width(&n.ty)?)?,
            P::Unop(op, a) => {
                let a = name(*a)?;
                if let Self::Function = self
                    && let Some(word_op) = WordUnary::from_pir(*op)
                {
                    return Ok(word_op.apply(&a));
                }
                match op {
                    Unop::Identity => a,
                    Unop::Neg => format!("{root}BitVec.neg {a}"),
                    Unop::Not => self.complement(&a),
                    Unop::Reverse => format!("{root}BitVec.reverse {a}"),
                    Unop::OrReduce => format!("{root}BitVec.ofBool ({a} != 0)"),
                    Unop::AndReduce => {
                        format!("{root}BitVec.ofBool ({a} == {root}BitVec.allOnes _)")
                    }
                    Unop::XorReduce => match self {
                        Self::Function => format!("{a}.cpop.setWidth 1"),
                        Self::Block => format!("L.BitVec.setWidth 1 (L.BitVec.cpop {a})"),
                    },
                }
            }
            P::Nary(NaryOp::Concat, rs) if rs.is_empty() => "0".to_owned(),
            P::Nary(op, rs) => {
                let named = match op {
                    NaryOp::And | NaryOp::Nand => "and",
                    NaryOp::Or | NaryOp::Nor => "or",
                    NaryOp::Xor => "xor",
                    NaryOp::Concat => "append",
                };
                let args = match (self, op) {
                    (Self::Function, NaryOp::Concat) => balanced(&names(rs)?, "", " ++ "),
                    _ => balanced(&names(rs)?, &format!("{root}BitVec.{named} "), " "),
                };
                if matches!(op, NaryOp::Nand | NaryOp::Nor) {
                    self.complement(&format!("({args})"))
                } else {
                    args
                }
            }
            P::SignExt { arg, new_bit_count } => {
                self.resize("signExtend", *new_bit_count, &name(*arg)?)
            }
            P::ZeroExt { arg, new_bit_count } => {
                self.resize("setWidth", *new_bit_count, &name(*arg)?)
            }
            P::BitSlice { arg, start, width } => {
                format!("{root}BitVec.extractLsb' {start} {width} {}", name(*arg)?)
            }
            P::DynamicBitSlice {
                arg,
                start,
                width: w,
            } => format!(
                "{root}BitVec.extractLsb' {} {w} {}",
                self.limited_offset(&name(*start)?, width(graph.get_node_ty(*arg))?),
                name(*arg)?
            ),
            P::BitSliceUpdate {
                arg,
                start,
                update_value,
            } => format!(
                "{IR}.bitSliceUpdate {} {} {}",
                name(*arg)?,
                name(*start)?,
                name(*update_value)?
            ),
            P::Decode { arg, width } => {
                format!(
                    "{root}BitVec.twoPow {width} {}",
                    self.limited_offset(&name(*arg)?, *width)
                )
            }
            P::Encode { arg } => format!("{IR}.encode {} {}", width(&n.ty)?, name(*arg)?),
            P::OneHot { arg, lsb_prio } => {
                format!("{IR}.oneHot {lsb_prio} {}", name(*arg)?)
            }
            P::OneHotSel { selector, cases } => {
                format!("{IR}.oneHotSel {} {}", name(*selector)?, case_array(cases)?)
            }
            P::PrioritySel {
                selector,
                cases,
                default,
            } => format!(
                "{IR}.prioritySel {} {} {}",
                name(*selector)?,
                case_array(cases)?,
                name(default.ok_or_else(|| RenderError::Invalid(
                    "priority_sel requires a default".into()
                ))?)?
            ),
            P::Sel {
                selector,
                cases,
                default,
            } => {
                let fallback = select_fallback(*default, cases)
                    .ok_or_else(|| RenderError::Invalid("sel has no cases or default".into()))?;
                let cases = case_array(cases)?;
                self.lookup(&cases, &name(*selector)?, &name(fallback)?)
            }
            _ => return Err(RenderError::Unsupported),
        })
    }
}
