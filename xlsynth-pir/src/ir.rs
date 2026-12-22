// SPDX-License-Identifier: Apache-2.0

//! Typed XLS IR nodes, graphs, and package members shared by the parser and
//! verifier.

#![allow(unused)]

use std::collections::{BTreeMap, HashMap, HashSet, hash_map::OccupiedError};

use crate::{IrFormatPreference, IrValue};

use crate::{ir, ir_parser, ir_utils::operands};

pub use crate::inout::{InoutBinding, InoutPiece};
pub use crate::ir_block::{Block, BlockPort, BlockReset, InoutNet, RegisterAccesses};

pub use xlsynth_ir_value::{ArrayTypeData, StartAndLimit, Type};

/// Returns the result type for `ext_normalize_left`.
pub fn ext_normalize_left_result_type(
    normalized_bit_count: usize,
    clz_bit_count: Option<usize>,
) -> Type {
    match clz_bit_count {
        Some(clz_bit_count) => Type::Tuple(vec![
            Box::new(Type::Bits(normalized_bit_count)),
            Box::new(Type::Bits(clz_bit_count)),
        ]),
        None => Type::Bits(normalized_bit_count),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binop {
    Add,
    Sub,

    Shll,
    Shrl,
    Shra,

    Smulp,
    Umulp,

    Eq,
    Ne,

    Uge,
    Ugt,
    Ult,
    Ule,

    // signed comparisons
    Sgt,
    Sge,
    Slt,
    Sle,

    Umul,
    Smul,

    Sdiv,
    Udiv,
    Umod,
    Smod,

    Gate,
}

impl Binop {
    /// Whether exchanging the operands preserves the entire result.
    pub fn is_commutative(self) -> bool {
        // For partial products only the sum of the two results is specified.
        matches!(
            self,
            Self::Add | Self::Eq | Self::Ne | Self::Umul | Self::Smul
        )
    }
}

pub fn operator_to_binop(operator: &str) -> Option<Binop> {
    match operator {
        // Shifts
        "shll" => Some(Binop::Shll),
        "shrl" => Some(Binop::Shrl),
        "shra" => Some(Binop::Shra),

        "smulp" => Some(Binop::Smulp),
        "umulp" => Some(Binop::Umulp),
        "umod" => Some(Binop::Umod),
        "eq" => Some(Binop::Eq),
        "ne" => Some(Binop::Ne),
        // signed comparisons
        "sgt" => Some(Binop::Sgt),
        "sge" => Some(Binop::Sge),
        "slt" => Some(Binop::Slt),
        "sle" => Some(Binop::Sle),
        // unsigned comparisons
        "uge" => Some(Binop::Uge),
        "ugt" => Some(Binop::Ugt),
        "ult" => Some(Binop::Ult),
        "ule" => Some(Binop::Ule),
        // arithmetic
        "add" => Some(Binop::Add),
        "sub" => Some(Binop::Sub),
        "umul" => Some(Binop::Umul),
        "smul" => Some(Binop::Smul),
        "sdiv" => Some(Binop::Sdiv),
        "udiv" => Some(Binop::Udiv),
        "umod" => Some(Binop::Umod),
        "smod" => Some(Binop::Smod),

        // "special" operations
        "gate" => Some(Binop::Gate),
        _ => None,
    }
}

pub fn binop_to_operator(binop: Binop) -> &'static str {
    match binop {
        Binop::Add => "add",
        Binop::Shll => "shll",
        Binop::Shrl => "shrl",
        Binop::Shra => "shra",
        Binop::Smulp => "smulp",
        Binop::Umulp => "umulp",
        Binop::Eq => "eq",
        Binop::Ne => "ne",
        Binop::Uge => "uge",
        Binop::Ugt => "ugt",
        Binop::Ult => "ult",
        Binop::Ule => "ule",
        Binop::Sgt => "sgt",
        Binop::Sge => "sge",
        Binop::Slt => "slt",
        Binop::Sle => "sle",
        Binop::Sub => "sub",
        Binop::Umul => "umul",
        Binop::Smul => "smul",
        Binop::Gate => "gate",
        Binop::Sdiv => "sdiv",
        Binop::Udiv => "udiv",
        Binop::Umod => "umod",
        Binop::Smod => "smod",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unop {
    Neg,
    Not,
    Identity,
    Reverse,
    OrReduce,
    AndReduce,
    XorReduce,
}

/// Selects the adder architecture used when lowering `ext_nary_add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub enum ExtNaryAddArchitecture {
    RippleCarry,
    KoggeStone,
    BrentKung,
}

impl ExtNaryAddArchitecture {
    /// Parses the textual PIR spelling for an n-way adder architecture.
    pub fn from_ir_identifier(value: &str) -> Result<Self, String> {
        match value {
            "ripple_carry" => Ok(Self::RippleCarry),
            "kogge_stone" => Ok(Self::KoggeStone),
            "brent_kung" => Ok(Self::BrentKung),
            _ => Err(format!(
                "unknown ext_nary_add arch {:?}; expected ripple_carry, kogge_stone, or brent_kung",
                value
            )),
        }
    }
}

impl std::fmt::Display for ExtNaryAddArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RippleCarry => write!(f, "ripple_carry"),
            Self::KoggeStone => write!(f, "kogge_stone"),
            Self::BrentKung => write!(f, "brent_kung"),
        }
    }
}

pub fn operator_to_unop(operator: &str) -> Option<Unop> {
    match operator {
        "neg" => Some(Unop::Neg),
        "not" => Some(Unop::Not),
        "identity" => Some(Unop::Identity),
        "reverse" => Some(Unop::Reverse),
        "or_reduce" => Some(Unop::OrReduce),
        "and_reduce" => Some(Unop::AndReduce),
        "xor_reduce" => Some(Unop::XorReduce),
        _ => None,
    }
}

pub fn unop_to_operator(unop: Unop) -> &'static str {
    match unop {
        Unop::Neg => "neg",
        Unop::Not => "not",
        Unop::Identity => "identity",
        Unop::Reverse => "reverse",
        Unop::OrReduce => "or_reduce",
        Unop::AndReduce => "and_reduce",
        Unop::XorReduce => "xor_reduce",
    }
}

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub enum NaryOp {
    And,
    Nor,
    Or,
    Xor,
    Nand,
    Concat,
}

impl NaryOp {
    /// Whether permuting the operands preserves the result. NAND and NOR
    /// are commutative even though they are not associative.
    pub fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::And | Self::Or | Self::Xor | Self::Nand | Self::Nor
        )
    }
}

pub fn operator_to_nary_op(operator: &str) -> Option<NaryOp> {
    match operator {
        "and" => Some(NaryOp::And),
        "nor" => Some(NaryOp::Nor),
        "or" => Some(NaryOp::Or),
        "xor" => Some(NaryOp::Xor),
        "nand" => Some(NaryOp::Nand),
        "concat" => Some(NaryOp::Concat),
        _ => None,
    }
}

pub fn nary_op_to_operator(nary_op: NaryOp) -> &'static str {
    match nary_op {
        NaryOp::And => "and",
        NaryOp::Nor => "nor",
        NaryOp::Or => "or",
        NaryOp::Xor => "xor",
        NaryOp::Nand => "nand",
        NaryOp::Concat => "concat",
    }
}

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct NodeRef {
    pub index: usize,
}

/// Describes one operand contribution to an `ext_nary_add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExtNaryAddTerm {
    pub operand: NodeRef,
    pub signed: bool,
    pub negated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NodePayload {
    Nil,
    /// A function parameter; its name, type, and textual ID belong to the node.
    Param,
    /// A block input; unlike a function parameter it has no signature ordinal.
    InputPort {
        name: String,
        sv_type: Option<String>,
    },
    /// A block output sink. Its node type is `()`, and its port type is the
    /// type of `arg`.
    OutputPort {
        name: String,
        arg: NodeRef,
        sv_type: Option<String>,
    },
    Tuple(Vec<NodeRef>),
    Array(Vec<NodeRef>),
    /// Concatenates one or more same-element-typed arrays.
    ArrayConcat(Vec<NodeRef>),
    /// array_slice(array, start, width=<width>) -> Array
    /// Returns a slice of the input array consisting of `width` consecutive
    /// elements starting at `start`. If any selected index is out-of-bounds,
    /// the last element of the array is used for that position (XLS semantics).
    ArraySlice {
        array: NodeRef,
        start: NodeRef,
        width: usize,
    },
    TupleIndex {
        tuple: NodeRef,
        index: usize,
    },
    Binop(Binop, NodeRef, NodeRef),
    Unop(Unop, NodeRef),
    Literal(IrValue),
    SignExt {
        arg: NodeRef,
        new_bit_count: usize,
    },
    ZeroExt {
        arg: NodeRef,
        new_bit_count: usize,
    },
    ArrayUpdate {
        array: NodeRef,
        value: NodeRef,
        indices: Vec<NodeRef>,
        assumed_in_bounds: bool,
    },
    ArrayIndex {
        array: NodeRef,
        indices: Vec<NodeRef>,
        assumed_in_bounds: bool,
    },
    DynamicBitSlice {
        arg: NodeRef,
        start: NodeRef,
        width: usize,
    },
    BitSlice {
        arg: NodeRef,
        start: usize,
        width: usize,
    },
    BitSliceUpdate {
        arg: NodeRef,
        start: NodeRef,
        update_value: NodeRef,
    },
    /// Declares a public bidirectional port with a full-width passive binding.
    ExtInoutPort {
        name: String,
        port_type: Type,
        net: InoutBinding,
        sv_type: Option<String>,
    },
    /// Samples the resolved value of a declared electrical net.
    ExtInoutRead {
        net: String,
    },
    /// Drives the named net while the whole-net enable is asserted.
    ExtInoutDrive {
        net: String,
        drive: NodeRef,
        output_enable: NodeRef,
    },
    /// Connects a child inout port to local net spans in this block.
    ExtInstantiationInout {
        instantiation: String,
        port_name: String,
        net: InoutBinding,
    },
    /// Extension (non-upstream) op: carry-out bit of addition.
    ///
    /// Semantics: for `lhs, rhs: bits[w]` and `c_in: bits[1]`, returns
    /// `bit_slice(zero_ext(lhs,w+1) + zero_ext(rhs,w+1) + zero_ext(c_in,w+1),
    /// start=w, width=1)`.
    ExtCarryOut {
        lhs: NodeRef,
        rhs: NodeRef,
        c_in: NodeRef,
    },
    /// Extension (non-upstream) op: specialized lowering for the idiom
    /// `encode(one_hot(x, lsb_prio=<...>))`.
    ///
    /// Semantics: equivalent to `encode(one_hot(arg, lsb_prio=...))`.
    ///
    /// Notably, this preserves the sentinel semantics of
    /// `encode(one_hot(...))`: when `arg` is all-zeros, the result is the
    /// index `N` (where `arg: bits[N]`), which corresponds to the extra
    /// one-hot bit produced by `one_hot`.
    ExtPrioEncode {
        arg: NodeRef,
        lsb_prio: bool,
    },
    /// Extension (non-upstream) op: count the number of leading zeros in a
    /// bits-typed operand.
    ///
    /// Semantics: for `arg: bits[N]`, returns the number of consecutive zeros
    /// starting at the MSb edge, plus `offset`, as `bits[new_bit_count]`. As
    /// with `clz`, an all-zero input contributes the count `N`.
    ExtClz {
        arg: NodeRef,
        offset: usize,
        new_bit_count: usize,
    },
    /// Extension (non-upstream) op: normalize a bits-typed operand left by its
    /// leading-zero count plus a static shift offset.
    ///
    /// Semantics: for `arg: bits[N]`, zero-extend `arg` to
    /// `bits[normalized_bit_count]` and logically shift it left by
    /// `clz(arg) + shift_offset`. If `clz_bit_count` is present, the result is
    /// `(normalized, clz(arg))`; otherwise the result is only `normalized`.
    ExtNormalizeLeft {
        arg: NodeRef,
        shift_offset: usize,
        normalized_bit_count: usize,
        clz_bit_count: Option<usize>,
    },
    /// Extension (non-upstream) op: build a low-bit mask from a dynamic count.
    ///
    /// Semantics: for result type `bits[N]`, returns `(bits[N]:1 << count) -
    /// bits[N]:1`, with the `bits[0]` case returning the unique zero-width
    /// value. Counts greater than or equal to `N` saturate to all ones.
    ExtMaskLow {
        count: NodeRef,
    },
    /// Extended (non-upstream) op: add zero or more bits operands after
    /// resizing each to the result width.
    ///
    /// Semantics: if the node result type is `bits[w]`, each term operand is
    /// resized to `bits[w]` using its `signed` flag, optionally negated in
    /// `bits[w]`, then all resized term values are added modulo `2^w`. With
    /// zero operands, the result is `bits[w]:0`.
    ExtNaryAdd {
        terms: Vec<ExtNaryAddTerm>,
        arch: Option<ExtNaryAddArchitecture>,
    },
    Assert {
        token: NodeRef,
        activate: NodeRef,
        message: String,
        label: String,
    },
    Trace {
        token: NodeRef,
        activated: NodeRef,
        format: String,
        verbosity: i64,
        operands: Vec<NodeRef>,
    },
    InstantiationInput {
        instantiation: String,
        port_name: String,
        arg: NodeRef,
    },
    InstantiationOutput {
        instantiation: String,
        port_name: String,
    },
    RegisterRead {
        register: String,
    },
    RegisterWrite {
        arg: NodeRef,
        register: String,
        load_enable: Option<NodeRef>,
        reset: Option<NodeRef>,
    },
    AfterAll(Vec<NodeRef>),
    Nary(NaryOp, Vec<NodeRef>),
    Invoke {
        to_apply: String,
        operands: Vec<NodeRef>,
    },
    /// Applies a unary function to each element of a fixed-length array.
    Map {
        array: NodeRef,
        to_apply: String,
    },
    PrioritySel {
        selector: NodeRef,
        cases: Vec<NodeRef>,
        default: Option<NodeRef>,
    },
    OneHotSel {
        selector: NodeRef,
        cases: Vec<NodeRef>,
    },
    OneHot {
        arg: NodeRef,
        lsb_prio: bool,
    },
    Sel {
        selector: NodeRef,
        cases: Vec<NodeRef>,
        default: Option<NodeRef>,
    },
    Cover {
        predicate: NodeRef,
        label: String,
    },
    Decode {
        arg: NodeRef,
        width: usize,
    },
    Encode {
        arg: NodeRef,
    },
    // Counted for loop: initializes with `init`, runs for `trip_count` times
    // with stride `stride`, applying the function `body` each iteration.
    CountedFor {
        init: NodeRef,
        trip_count: usize,
        stride: usize,
        body: String,
        /// Additional invariant operands passed to the loop body after the
        /// induction variable and loop-carry.
        ///
        /// If there are N entries here, the callee body is invoked with
        /// signature like: body(i, acc, inv0, ..., inv{N-1}).
        invariant_args: Vec<NodeRef>,
    },
}

impl NodePayload {
    /// Whether this operation directly produces an observable event, even
    /// when its result is unused. Calls inherit effects from their callees.
    /// Block ports and register writes are separate scheduling roots.
    pub fn is_side_effecting(&self) -> bool {
        matches!(
            self,
            Self::Assert { .. } | Self::Trace { .. } | Self::Cover { .. }
        )
    }

    /// The function referenced by this operation, even for an empty iteration.
    pub fn callee_name(&self) -> Option<&str> {
        match self {
            Self::Invoke { to_apply, .. } | Self::Map { to_apply, .. } => Some(to_apply),
            Self::CountedFor { body, .. } => Some(body),
            _ => None,
        }
    }

    pub fn is_extension_op(&self) -> bool {
        matches!(
            self,
            NodePayload::ExtInoutPort { .. }
                | NodePayload::ExtInoutRead { .. }
                | NodePayload::ExtInoutDrive { .. }
                | NodePayload::ExtInstantiationInout { .. }
                | NodePayload::ExtCarryOut { .. }
                | NodePayload::ExtPrioEncode { .. }
                | NodePayload::ExtClz { .. }
                | NodePayload::ExtNormalizeLeft { .. }
                | NodePayload::ExtMaskLow { .. }
                | NodePayload::ExtNaryAdd { .. }
        )
    }

    pub fn get_operator(&self) -> &str {
        match self {
            NodePayload::Nil => "nil",
            NodePayload::Param => "param",
            NodePayload::ExtInoutPort { .. } => "ext_inout_port",
            NodePayload::ExtInoutRead { .. } => "ext_inout_read",
            NodePayload::ExtInoutDrive { .. } => "ext_inout_drive",
            NodePayload::ExtInstantiationInout { .. } => "ext_instantiation_inout",
            NodePayload::InputPort { .. } => "input_port",
            NodePayload::OutputPort { .. } => "output_port",
            NodePayload::Tuple(_) => "tuple",
            NodePayload::Array(_) => "array",
            NodePayload::ArrayConcat(_) => "array_concat",
            NodePayload::ArraySlice { .. } => "array_slice",
            NodePayload::TupleIndex { .. } => "tuple_index",
            NodePayload::Binop(op, _, _) => binop_to_operator(*op),
            NodePayload::Unop(op, _) => unop_to_operator(*op),
            NodePayload::Literal(_) => "literal",
            NodePayload::SignExt { .. } => "sign_ext",
            NodePayload::ZeroExt { .. } => "zero_ext",
            NodePayload::ArrayUpdate { .. } => "array_update",
            NodePayload::ArrayIndex { .. } => "array_index",
            NodePayload::DynamicBitSlice { .. } => "dynamic_bit_slice",
            NodePayload::BitSlice { .. } => "bit_slice",
            NodePayload::BitSliceUpdate { .. } => "bit_slice_update",
            NodePayload::ExtCarryOut { .. } => "ext_carry_out",
            NodePayload::ExtPrioEncode { .. } => "ext_prio_encode",
            NodePayload::ExtClz { .. } => "ext_clz",
            NodePayload::ExtNormalizeLeft { .. } => "ext_normalize_left",
            NodePayload::ExtMaskLow { .. } => "ext_mask_low",
            NodePayload::ExtNaryAdd { .. } => "ext_nary_add",
            NodePayload::Assert { .. } => "assert",
            NodePayload::Trace { .. } => "trace",
            NodePayload::InstantiationInput { .. } => "instantiation_input",
            NodePayload::InstantiationOutput { .. } => "instantiation_output",
            NodePayload::RegisterRead { .. } => "register_read",
            NodePayload::RegisterWrite { .. } => "register_write",
            NodePayload::AfterAll(_) => "after_all",
            NodePayload::Nary(op, _) => nary_op_to_operator(*op),
            NodePayload::Invoke { .. } => "invoke",
            NodePayload::Map { .. } => "map",
            NodePayload::PrioritySel { .. } => "priority_sel",
            NodePayload::OneHotSel { .. } => "one_hot_sel",
            NodePayload::OneHot { .. } => "one_hot",
            NodePayload::Sel { .. } => "sel",
            NodePayload::Cover { .. } => "cover",
            NodePayload::Decode { .. } => "decode",
            NodePayload::Encode { .. } => "encode",
            NodePayload::CountedFor { .. } => "counted_for",
        }
    }

    pub fn validate(&self, f: &NodeGraph) -> Result<(), String> {
        match self {
            NodePayload::Nil => Ok(()),
            NodePayload::Param => Ok(()),
            NodePayload::Tuple(_) => Ok(()),
            NodePayload::Array(_) => Ok(()),
            NodePayload::ArrayConcat(_) => Ok(()),
            NodePayload::TupleIndex { tuple, index } => {
                if tuple.index >= f.nodes.len() {
                    return Err(format!(
                        "tuple index {} is out of bounds for tuple of length {}",
                        index,
                        f.nodes.len()
                    ));
                }
                Ok(())
            }
            NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => {
                let case_ty = f.get_node_ty(cases[0]);
                for case in cases.iter() {
                    if f.get_node_ty(*case) != case_ty {
                        return Err(format!("all cases must be the same type"));
                    }
                }
                if let Some(default) = default {
                    if f.get_node_ty(*default) != case_ty {
                        return Err(format!("default must be the same type as the cases"));
                    }
                }
                Ok(())
            }
            NodePayload::OneHotSel { selector, cases } => {
                // Validate that the cases all are the same type.
                let case_ty = f.get_node_ty(cases[0]);
                for case in cases.iter() {
                    if f.get_node_ty(*case) != case_ty {
                        return Err(format!("all cases must be the same type"));
                    }
                }
                Ok(())
            }
            NodePayload::ExtNaryAdd { terms, arch: _ } => {
                for term in terms.iter() {
                    if !matches!(f.get_node_ty(term.operand), Type::Bits(_)) {
                        return Err("ext_nary_add operands must be bits-typed".to_string());
                    }
                }
                Ok(())
            }
            NodePayload::ExtClz {
                arg,
                new_bit_count: _,
                ..
            } => {
                if !matches!(f.get_node_ty(*arg), Type::Bits(_)) {
                    return Err("ext_clz arg must be bits-typed".to_string());
                }
                Ok(())
            }
            NodePayload::ExtNormalizeLeft { arg, .. } => {
                if !matches!(f.get_node_ty(*arg), Type::Bits(_)) {
                    return Err("ext_normalize_left arg must be bits-typed".to_string());
                }
                Ok(())
            }
            NodePayload::ExtMaskLow { count } => {
                if !matches!(f.get_node_ty(*count), Type::Bits(_)) {
                    return Err("ext_mask_low count must be bits-typed".to_string());
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    fn to_string_components(&self, f: &NodeGraph, opts: &NodeRenderOptions) -> Option<Vec<String>> {
        let format_operand = |node_ref: NodeRef| -> String { operand_to_string(f, node_ref, opts) };
        let format_operands = |node_refs: &[NodeRef]| -> Vec<String> {
            node_refs
                .iter()
                .map(|node_ref| format_operand(*node_ref))
                .collect()
        };
        let result = match self {
            NodePayload::InputPort { name, sv_type }
            | NodePayload::ExtInoutPort { name, sv_type, .. } => {
                let mut parts = vec![format!("name={name}")];
                if let NodePayload::ExtInoutPort { net, .. } = self {
                    parts.push(format!("net={net}"));
                }
                if let Some(sv_type) = sv_type {
                    parts.push(format!("sv_type=\"{}\"", escape_xls_ir_string(sv_type)));
                }
                parts
            }
            NodePayload::ExtInoutRead { net } => vec![format!("net={net}")],
            NodePayload::ExtInoutDrive {
                net,
                drive,
                output_enable,
            } => vec![
                format_operand(*drive),
                format_operand(*output_enable),
                format!("net={net}"),
            ],
            NodePayload::ExtInstantiationInout {
                instantiation,
                port_name,
                net,
            } => vec![
                format!("instantiation={instantiation}"),
                format!("port_name={port_name}"),
                format!("net={net}"),
            ],
            NodePayload::OutputPort { name, arg, sv_type } => {
                let mut parts = vec![format_operand(*arg), format!("name={name}")];
                if let Some(sv_type) = sv_type {
                    parts.push(format!("sv_type=\"{}\"", escape_xls_ir_string(sv_type)));
                }
                parts
            }
            NodePayload::Tuple(nodes) => format_operands(nodes),
            NodePayload::Array(nodes) => format_operands(nodes),
            NodePayload::ArrayConcat(nodes) => format_operands(nodes),
            NodePayload::ArraySlice {
                array,
                start,
                width,
            } => vec![
                format_operand(*array),
                format_operand(*start),
                format!("width={}", width),
            ],
            NodePayload::TupleIndex { tuple, index } => {
                vec![format_operand(*tuple), format!("index={}", index)]
            }
            NodePayload::Binop(_, lhs, rhs) => vec![format_operand(*lhs), format_operand(*rhs)],
            NodePayload::ExtCarryOut { lhs, rhs, c_in } => vec![
                format_operand(*lhs),
                format_operand(*rhs),
                format_operand(*c_in),
            ],
            NodePayload::ExtPrioEncode { arg, lsb_prio } => {
                vec![format_operand(*arg), format!("lsb_prio={}", lsb_prio)]
            }
            NodePayload::ExtClz {
                arg,
                offset,
                new_bit_count,
            } => vec![
                format_operand(*arg),
                format!("offset={}", offset),
                format!("new_bit_count={}", new_bit_count),
            ],
            NodePayload::ExtNormalizeLeft {
                arg,
                shift_offset,
                normalized_bit_count,
                clz_bit_count,
            } => {
                let mut attrs = vec![
                    format_operand(*arg),
                    format!("shift_offset={}", shift_offset),
                    format!("normalized_bit_count={}", normalized_bit_count),
                ];
                if let Some(clz_bit_count) = clz_bit_count {
                    attrs.push(format!("clz_bit_count={}", clz_bit_count));
                }
                attrs
            }
            NodePayload::ExtMaskLow { count } => vec![format_operand(*count)],
            NodePayload::ExtNaryAdd { terms, arch } => {
                let mut attrs: Vec<String> = terms
                    .iter()
                    .map(|term| format_operand(term.operand))
                    .collect();
                attrs.push(format!(
                    "signed=[{}]",
                    terms
                        .iter()
                        .map(|term| term.signed.to_string())
                        .collect::<Vec<String>>()
                        .join(", ")
                ));
                attrs.push(format!(
                    "negated=[{}]",
                    terms
                        .iter()
                        .map(|term| term.negated.to_string())
                        .collect::<Vec<String>>()
                        .join(", ")
                ));
                if let Some(arch) = arch {
                    attrs.push(format!("arch={}", arch));
                }
                attrs
            }
            NodePayload::Unop(_, arg) => vec![format_operand(*arg)],
            NodePayload::Literal(value) => {
                let value_str = if opts.inline_literals {
                    value.to_string_fmt(IrFormatPreference::Hex)
                } else {
                    value.to_string_fmt_no_prefix(IrFormatPreference::Default)
                };
                vec![format!("value={}", value_str)]
            }
            NodePayload::SignExt { arg, new_bit_count } => vec![
                format_operand(*arg),
                format!("new_bit_count={}", new_bit_count),
            ],
            NodePayload::ZeroExt { arg, new_bit_count } => vec![
                format_operand(*arg),
                format!("new_bit_count={}", new_bit_count),
            ],
            NodePayload::ArrayUpdate {
                array,
                value,
                indices,
                assumed_in_bounds,
            } => {
                let mut attrs = vec![
                    format_operand(*array),
                    format_operand(*value),
                    format!("indices=[{}]", format_operands(indices).join(", ")),
                ];
                if *assumed_in_bounds {
                    attrs.push("assumed_in_bounds=true".to_string());
                }
                attrs
            }
            NodePayload::ArrayIndex {
                array,
                indices,
                assumed_in_bounds,
            } => {
                let mut attrs = vec![
                    format_operand(*array),
                    format!("indices=[{}]", format_operands(indices).join(", ")),
                ];
                if *assumed_in_bounds {
                    attrs.push("assumed_in_bounds=true".to_string());
                }
                attrs
            }
            NodePayload::DynamicBitSlice { arg, start, width } => vec![
                format_operand(*arg),
                format_operand(*start),
                format!("width={}", width),
            ],
            NodePayload::BitSlice { arg, start, width } => vec![
                format_operand(*arg),
                format!("start={}", start),
                format!("width={}", width),
            ],
            NodePayload::BitSliceUpdate {
                arg,
                start,
                update_value,
            } => vec![
                format_operand(*arg),
                format_operand(*start),
                format_operand(*update_value),
            ],
            NodePayload::Assert {
                token,
                activate,
                message,
                label,
            } => {
                let mut attrs = vec![
                    format_operand(*token),
                    format_operand(*activate),
                    format!("message=\"{}\"", escape_xls_ir_string(message)),
                ];
                if !label.is_empty() {
                    attrs.push(format!("label=\"{}\"", escape_xls_ir_string(label)));
                }
                attrs
            }
            NodePayload::Trace {
                token,
                activated,
                format,
                verbosity,
                operands,
            } => {
                let mut attrs = vec![
                    format_operand(*token),
                    format_operand(*activated),
                    format!("format=\"{}\"", escape_xls_ir_string(format)),
                    format!("data_operands=[{}]", format_operands(operands).join(", ")),
                ];
                attrs.push(format!("verbosity={verbosity}"));
                attrs
            }
            NodePayload::InstantiationInput {
                instantiation,
                port_name,
                arg,
            } => vec![
                format_operand(*arg),
                format!("instantiation={}", instantiation),
                format!("port_name={}", port_name),
            ],
            NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } => vec![
                format!("instantiation={}", instantiation),
                format!("port_name={}", port_name),
            ],
            NodePayload::RegisterRead { register } => vec![format!("register={}", register)],
            NodePayload::RegisterWrite {
                arg,
                register,
                load_enable,
                reset,
            } => {
                let mut parts = vec![format_operand(*arg), format!("register={}", register)];
                if let Some(le) = load_enable {
                    parts.push(format!("load_enable={}", format_operand(*le)));
                }
                if let Some(rst) = reset {
                    parts.push(format!("reset={}", format_operand(*rst)));
                }
                parts
            }
            NodePayload::AfterAll(nodes) => format_operands(nodes),
            NodePayload::Nary(_, nodes) => format_operands(nodes),
            NodePayload::Invoke { to_apply, operands } => {
                let mut parts = format_operands(operands);
                parts.push(format!("to_apply={}", to_apply));
                parts
            }
            NodePayload::Map { array, to_apply } => {
                vec![format_operand(*array), format!("to_apply={to_apply}")]
            }
            NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => {
                let mut parts = vec![
                    format_operand(*selector),
                    format!("cases=[{}]", format_operands(cases).join(", ")),
                ];
                if let Some(default) = default {
                    parts.push(format!("default={}", format_operand(*default)));
                }
                parts
            }
            NodePayload::OneHotSel { selector, cases } => vec![
                format_operand(*selector),
                format!("cases=[{}]", format_operands(cases).join(", ")),
            ],
            NodePayload::OneHot { arg, lsb_prio } => {
                vec![format_operand(*arg), format!("lsb_prio={}", lsb_prio)]
            }
            NodePayload::Sel {
                selector,
                cases,
                default,
            } => {
                let mut parts = vec![
                    format_operand(*selector),
                    format!("cases=[{}]", format_operands(cases).join(", ")),
                ];
                if let Some(default) = default {
                    parts.push(format!("default={}", format_operand(*default)));
                }
                parts
            }
            NodePayload::Cover { predicate, label } => {
                vec![
                    format_operand(*predicate),
                    format!("label=\"{}\"", escape_xls_ir_string(label)),
                ]
            }
            NodePayload::Decode { arg, width } => {
                vec![format_operand(*arg), format!("width={}", width)]
            }
            NodePayload::Encode { arg } => vec![format_operand(*arg)],
            NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } => {
                let mut parts = vec![
                    format_operand(*init),
                    format!("trip_count={}", trip_count),
                    format!("stride={}", stride),
                    format!("body={}", body),
                ];
                if !invariant_args.is_empty() {
                    parts.push(format!(
                        "invariant_args=[{}]",
                        format_operands(invariant_args).join(", ")
                    ));
                }
                parts
            }
            NodePayload::Param | NodePayload::Nil => return None,
        };
        Some(result)
    }
}

/// Returns a human-oriented textual identifier for a node reference.
///
/// - For `param` nodes, returns the parameter's name.
/// - For other nodes, returns the node's `name` if present, otherwise
///   `"<operator>.<text_id>"`.
pub fn node_textual_id(f: &NodeGraph, nr: NodeRef) -> String {
    let node = f.get_node(nr);
    match node.payload {
        NodePayload::Param => node.name.clone().expect("Param node should have a name"),
        _ => match &node.name {
            Some(n) => n.clone(),
            None => format!("{}.{}", node.payload.get_operator(), node.text_id),
        },
    }
}

/// Options for rendering the textual form of an IR node. Not all options are
/// parsable. These non-parsable options exist for emitting a richer form for
/// human/AI consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeRenderOptions {
    /// Add types to the operands. Example: add(x: bits[8], y: bits[8])
    /// Not parsable.
    pub typed_operands: bool,
    /// Emit literals inline. Example: add(x, my_literal: bits[8]:0x1234)
    /// Not parsable.
    pub inline_literals: bool,
    /// Include node id, i.e. `id=xxxx`.
    pub include_id: bool,
    /// Incllude source position, i.e. `pos=xxxx`.
    pub include_pos: bool,
}

impl Default for NodeRenderOptions {
    fn default() -> Self {
        Self {
            typed_operands: false,
            inline_literals: false,
            include_id: true,
            include_pos: true,
        }
    }
}

fn operand_to_string(f: &NodeGraph, nr: NodeRef, opts: &NodeRenderOptions) -> String {
    let node = f.get_node(nr);
    let name = node_textual_id(f, nr);
    if opts.inline_literals {
        if let NodePayload::Literal(value) = &node.payload {
            let value_text = value.to_string_fmt(IrFormatPreference::Hex);
            return format!("{}: {}", name, value_text);
        }
    }
    if opts.typed_operands {
        format!("{}: {}", name, node.ty)
    } else {
        name
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    /// All nodes have known ids.
    pub text_id: usize,
    /// Some nodes also have names -- params must have names, other nodes
    /// optionally have names.
    pub name: Option<String>,
    pub ty: Type,
    pub payload: NodePayload,
    pub pos: Option<PosData>,
}

impl Node {
    /// Replaces an operator, preserving its ID, source positions and any
    /// user-assigned name. Explicit `operator.<id>` names follow the new
    /// operator.
    pub fn replace_payload(&mut self, replacement: NodePayload) {
        if self
            .name
            .as_deref()
            .and_then(|name| name.strip_prefix(self.payload.get_operator()))
            .and_then(|suffix| suffix.strip_prefix('.'))
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
        {
            self.name = None;
        }
        self.payload = replacement;
    }

    /// Returns a parameter's required name from its canonical graph node.
    pub fn param_name(&self) -> &str {
        assert!(
            matches!(self.payload, NodePayload::Param),
            "expected parameter node"
        );
        self.name
            .as_deref()
            .expect("parameter node must have a name")
    }

    pub fn to_string(&self, f: &NodeGraph) -> Option<String> {
        self.to_string_with_options(f, &NodeRenderOptions::default())
    }

    pub fn to_string_with_options(
        &self,
        f: &NodeGraph,
        opts: &NodeRenderOptions,
    ) -> Option<String> {
        let components = self.payload.to_string_components(f, opts)?;
        Some(self.render_with_components(components, opts))
    }

    /// Renders the opcode arguments together with the node's ID and source
    /// positions.
    fn render_with_components(
        &self,
        mut components: Vec<String>,
        opts: &NodeRenderOptions,
    ) -> String {
        let name_str = if let Some(name) = &self.name {
            format!("{}", name)
        } else {
            format!("{}.{}", self.payload.get_operator(), self.text_id)
        };
        if opts.include_id {
            components.push(format!("id={}", self.text_id));
        }
        if opts.include_pos {
            if let Some(pos_list) = &self.pos {
                if !pos_list.is_empty() {
                    components.push(format!(
                        "pos=[{}]",
                        pos_list
                            .iter()
                            .map(|p| format!("({},{},{})", p.fileno, p.lineno, p.colno))
                            .collect::<Vec<String>>()
                            .join(", ")
                    ));
                }
            }
        }
        let payload_str = format!("{}({})", self.payload.get_operator(), components.join(", "));
        format!("{}: {} = {}", name_str, self.ty, payload_str)
    }

    pub fn to_signature_string(&self, f: &NodeGraph) -> String {
        let operands_str = operands(&self.payload)
            .iter()
            .map(|o| f.get_node(*o).ty.to_string())
            .collect::<Vec<String>>()
            .join(", ");
        let attrs_str = match &self.payload {
            NodePayload::Decode { width, .. } => format!(", width={}", width),
            NodePayload::BitSlice {
                start,
                width,
                arg: _,
            } => format!(", start={}, width={}", start, width),
            NodePayload::ArraySlice { width, .. } => format!(", width={}", width),
            NodePayload::SignExt { new_bit_count, .. }
            | NodePayload::ZeroExt { new_bit_count, .. } => {
                format!(", new_bit_count={}", new_bit_count)
            }
            NodePayload::ExtClz {
                offset,
                new_bit_count,
                ..
            } => {
                format!(", offset={}, new_bit_count={}", offset, new_bit_count)
            }
            NodePayload::ExtNormalizeLeft {
                shift_offset,
                normalized_bit_count,
                clz_bit_count,
                ..
            } => {
                let mut attrs = format!(
                    ", shift_offset={}, normalized_bit_count={}",
                    shift_offset, normalized_bit_count
                );
                if let Some(clz_bit_count) = clz_bit_count {
                    attrs.push_str(&format!(", clz_bit_count={}", clz_bit_count));
                }
                attrs
            }
            _ => "".to_string(),
        };
        format!(
            "{}({}{}) -> {}",
            self.payload.get_operator(),
            operands_str,
            attrs_str,
            self.ty
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunctionType {
    pub param_types: Vec<Type>,
    pub return_type: Type,
}

/// Reset metadata before the parser resolves the port name to a block input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResetAttribute {
    pub port_name: String,
    pub asynchronous: bool,
    pub active_low: bool,
}

/// The original proc or function from which a block was lowered.
///
/// Package verification compares the decoded name and kind together. A proc
/// and a function with the same name identify different origins.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockProvenance {
    pub name: String,
    pub kind: BlockProvenanceKind,
}

/// The kind of XLS source member named by a block's provenance attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockProvenanceKind {
    Proc,
    Function,
}

/// The decoded XLS foreign function metadata used for external implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignFunctionData {
    /// XLS permits arbitrary bytes in the template, including non-UTF-8 data.
    pub code_template: Option<Vec<u8>>,
    pub delay_ps: Option<i32>,
}

/// The validated kind of an outer attribute on an IR function or block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OuterAttributeKind {
    NonSynth,
    /// Original block declaration shared by all concrete specializations.
    SourceBlock {
        file: String,
        name: String,
    },
    InitiationInterval(i64),
    FfiProto(ForeignFunctionData),
    /// The C-unescaped module signature textproto, which may contain non-UTF-8
    /// bytes.
    Signature(Vec<u8>),
    FuzzTest,
    ChannelPorts,
    Reset(ResetAttribute),
    Provenance,
}

/// A parsed outer attribute with its original IR spelling for lossless
/// emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OuterAttribute {
    kind: OuterAttributeKind,
    source: String,
}

impl OuterAttributeKind {
    pub(crate) fn source_block(file: &str, name: &str) -> Result<Self, String> {
        if !crate::ir_utils::is_valid_identifier_name(name)
            || !file.ends_with(".bx")
            || file.contains([':', '\\'])
            || file.split('/').any(|part| matches!(part, "" | "." | ".."))
            || file.chars().any(char::is_control)
        {
            return Err(format!(
                "invalid source_block '{file}:{name}': expected a relative BX file and a block identifier"
            ));
        }
        Ok(Self::SourceBlock {
            file: file.to_owned(),
            name: name.to_owned(),
        })
    }
}

impl OuterAttribute {
    /// Describe the original declaration using its logical source path.
    pub fn source_block(file: &str, name: &str) -> Result<Self, String> {
        let kind = OuterAttributeKind::source_block(file, name)?;
        let source = format!(
            r#"#[source_block("{}:{name}")]"#,
            escape_xls_ir_string(file)
        );
        Ok(Self::new(kind, source))
    }

    pub(crate) fn as_source_block(&self) -> Option<(&str, &str)> {
        match self.kind() {
            OuterAttributeKind::SourceBlock { file, name } => Some((file, name)),
            _ => None,
        }
    }

    pub(crate) fn new(kind: OuterAttributeKind, source: String) -> Self {
        Self { kind, source }
    }

    pub fn kind(&self) -> &OuterAttributeKind {
        &self.kind
    }

    /// Returns the original attribute text, including its delimiters.
    pub fn as_str(&self) -> &str {
        &self.source
    }
}

impl std::str::FromStr for OuterAttribute {
    type Err = ir_parser::ParseError;

    fn from_str(source: &str) -> Result<Self, Self::Err> {
        ir_parser::parse_outer_attribute(source)
    }
}

impl std::fmt::Display for OuterAttribute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The shared operation graph, independent of function or block interfaces.
#[derive(Debug, Clone)]
pub struct NodeGraph {
    pub name: String,
    pub nodes: Vec<Node>,
    pub outer_attrs: Vec<OuterAttribute>,
    pub inner_attrs: Vec<String>,
}

impl NodeGraph {
    /// Collects node, port and label names that must remain unique when
    /// inlining.
    pub(crate) fn occupied_node_names(&self) -> HashSet<String> {
        let mut names: HashSet<_> = self
            .nodes
            .iter()
            .filter_map(|node| node.name.clone())
            .collect();
        for node in &self.nodes {
            match &node.payload {
                NodePayload::InputPort { name, .. }
                | NodePayload::ExtInoutPort { name, .. }
                | NodePayload::OutputPort { name, .. }
                | NodePayload::Assert { label: name, .. }
                | NodePayload::Cover { label: name, .. } => {
                    names.insert(name.clone());
                }
                _ => {
                    // Other operations have no additional module-scoped names.
                }
            }
        }
        names
    }

    /// Rejects resolved pin operations before a consumer projects the graph to
    /// two-state values.
    pub fn reject_inouts(&self, backend: &str) -> Result<(), String> {
        for node in &self.nodes {
            let pin = match &node.payload {
                NodePayload::ExtInoutPort { name, .. } => name.clone(),
                NodePayload::ExtInoutRead { net } | NodePayload::ExtInoutDrive { net, .. } => {
                    net.clone()
                }
                NodePayload::ExtInstantiationInout { net, .. } => net.to_string(),
                _ => continue,
            };
            return Err(format!(
                "{backend}: {} '{}' in '{}' requires block-to-Verilog codegen",
                node.payload.get_operator(),
                pin,
                self.name
            ));
        }
        Ok(())
    }

    /// Returns the last `ffi_proto` declaration, which is the one XLS uses.
    pub fn ffi_proto(&self) -> Option<&ForeignFunctionData> {
        self.outer_attrs
            .iter()
            .rev()
            .find_map(|attr| match attr.kind() {
                OuterAttributeKind::FfiProto(data) => Some(data),
                _ => None,
            })
    }

    /// Creates an empty graph with the reserved non-emitted sentinel node.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: vec![Node {
                text_id: 0,
                name: None,
                ty: Type::nil(),
                payload: NodePayload::Nil,
                pos: None,
            }],
            outer_attrs: Vec::new(),
            inner_attrs: Vec::new(),
        }
    }

    pub fn node_refs(&self) -> Vec<NodeRef> {
        (0..self.nodes.len())
            .map(|i| NodeRef { index: i })
            .collect()
    }

    pub fn get_node(&self, node_ref: NodeRef) -> &Node {
        &self.nodes[node_ref.index]
    }

    pub fn get_node_ty(&self, node_ref: NodeRef) -> &Type {
        &self.get_node(node_ref).ty
    }

    pub fn get_node_mut(&mut self, node_ref: NodeRef) -> &mut Node {
        &mut self.nodes[node_ref.index]
    }
}

/// A function interface and return value over an operation graph.
#[derive(Debug, Clone)]
pub struct Fn {
    pub graph: NodeGraph,
    /// Parameter nodes in signature order, independent of node storage order.
    pub params: Vec<NodeRef>,
    pub ret_ty: Type,
    pub ret_node_ref: Option<NodeRef>,
}

impl std::ops::Deref for Fn {
    type Target = NodeGraph;

    fn deref(&self) -> &Self::Target {
        &self.graph
    }
}

impl std::ops::DerefMut for Fn {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.graph
    }
}

impl Fn {
    /// Borrows the canonical parameter nodes in signature order.
    pub fn param_nodes(&self) -> impl ExactSizeIterator<Item = &Node> + DoubleEndedIterator {
        self.params.iter().map(|node| self.get_node(*node))
    }

    /// Resolves a parameter's signature position without consulting textual
    /// IDs.
    pub fn param_index(&self, node: NodeRef) -> Option<usize> {
        self.params.iter().position(|param| *param == node)
    }

    /// Borrows a parameter by its position in the function signature.
    pub fn get_param(&self, index: usize) -> &Node {
        self.get_node(self.params[index])
    }

    pub fn get_type(&self) -> FunctionType {
        FunctionType {
            param_types: self.param_nodes().map(|p| p.ty.clone()).collect(),
            return_type: self.ret_ty.clone(),
        }
    }

    /// Checks that the signature refers exactly once to each parameter node.
    ///
    /// Node zero is the reserved Nil sentinel. Parameter order is carried by
    /// `params`, not by physical node positions or textual IDs.
    pub fn check_pir_layout_invariants(&self) -> Result<(), String> {
        crate::ir_verify::verify_function_signature(self).map_err(|error| error.to_string())
    }

    /// Drops unused parameters by name, rejecting parameters used by the body
    /// or returned directly.
    pub fn drop_params(mut self, params: &[String]) -> Result<Self, String> {
        let dropped = self
            .params
            .iter()
            .copied()
            .filter(|reference| {
                params
                    .iter()
                    .any(|name| name == self.get_node(*reference).param_name())
            })
            .collect::<Vec<_>>();
        for &reference in &dropped {
            if self.ret_node_ref == Some(reference)
                || self
                    .nodes
                    .iter()
                    .any(|node| operands(&node.payload).contains(&reference))
            {
                return Err(format!(
                    "Dropped parameter '{}' is still used by the function",
                    self.get_node(reference).param_name()
                ));
            }
        }
        self.params.retain(|reference| !dropped.contains(reference));
        for reference in dropped {
            self.nodes[reference.index].payload = NodePayload::Nil;
        }
        Ok(self)
    }
}

impl std::fmt::Display for Fn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", emit_fn(self, /* is_top= */ false))
    }
}

fn append_emitted_node_line(
    out: &mut String,
    func: &Fn,
    node_ref: NodeRef,
    comment: Option<String>,
) {
    let node = func.get_node(node_ref);
    let is_ret = func.ret_node_ref == Some(node_ref);
    let node_str = match &node.payload {
        NodePayload::Param => {
            // The signature alone represents a parameter unless the body must
            // carry its return marker or source positions.
            if !is_ret && node.pos.as_deref().unwrap_or_default().is_empty() {
                return;
            }
            node.render_with_components(
                vec![format!("name={}", node.param_name())],
                &NodeRenderOptions::default(),
            )
        }
        _ => {
            let Some(node_str) = node.to_string(func) else {
                return;
            };
            node_str
        }
    };
    out.push_str("  ");
    if is_ret {
        out.push_str("ret ");
    }
    out.push_str(&node_str);
    if let Some(comment) = comment {
        out.push_str("  // ");
        out.push_str(&comment);
    }
    out.push('\n');
}

/// Emits a function as text, including outer/inner attributes and body.
pub fn emit_fn(func: &Fn, is_top: bool) -> String {
    let mut out = String::new();
    // Outer attributes first
    for attr in &func.outer_attrs {
        out.push_str(attr.as_str());
        out.push('\n');
    }

    // Signature line
    let params_str = func
        .param_nodes()
        .map(|p| format!("{}: {} id={}", p.param_name(), p.ty, p.text_id))
        .collect::<Vec<String>>()
        .join(", ");
    let return_type_str = func.ret_ty.to_string();
    if is_top {
        out.push_str("top ");
    }
    out.push_str(&format!(
        "fn {}({}) -> {} {{\n",
        func.name, params_str, return_type_str
    ));

    // Inner attributes after signature
    for attr in &func.inner_attrs {
        out.push_str("  ");
        out.push_str(attr);
        out.push('\n');
    }

    // Body nodes.
    for (i, _node) in func.nodes.iter().enumerate() {
        let node_ref = NodeRef { index: i };
        append_emitted_node_line(&mut out, func, node_ref, None);
    }

    out.push('}');
    out
}

/// Emits a function as text, including outer/inner attributes and body,
/// allowing an optional end-of-line comment per node.
///
/// The comment is produced by `comment_fn` given the function and the node ref.
pub fn emit_fn_with_node_comments_full<F>(func: &Fn, is_top: bool, mut comment_fn: F) -> String
where
    F: FnMut(&Fn, NodeRef) -> Option<String>,
{
    let mut out = String::new();
    // Outer attributes first.
    for attr in &func.outer_attrs {
        out.push_str(attr.as_str());
        out.push('\n');
    }

    // Signature line.
    let params_str = func
        .param_nodes()
        .map(|p| format!("{}: {} id={}", p.param_name(), p.ty, p.text_id))
        .collect::<Vec<String>>()
        .join(", ");
    let return_type_str = func.ret_ty.to_string();
    if is_top {
        out.push_str("top ");
    }
    out.push_str(&format!(
        "fn {}({}) -> {} {{\n",
        func.name, params_str, return_type_str
    ));

    // Inner attributes after signature.
    for attr in &func.inner_attrs {
        out.push_str("  ");
        out.push_str(attr);
        out.push('\n');
    }

    // Body nodes.
    for (i, _node) in func.nodes.iter().enumerate() {
        let node_ref = NodeRef { index: i };
        let comment = comment_fn(func, node_ref);
        append_emitted_node_line(&mut out, func, node_ref, comment);
    }

    out.push('}');
    out
}

/// Emits a package as text, allowing a targeted override of function emission.
///
/// If `override_fn` returns `Some(text)` for a given function member, that text
/// is used; otherwise the package uses the default function/block emission.
pub fn emit_package_with_fn_override<F>(pkg: &Package, mut override_fn: F) -> String
where
    F: FnMut(&Fn, bool) -> Option<String>,
{
    let mut out = String::new();
    out.push_str(&format!("package {}\n\n", pkg.name));

    let mut sorted_file_ids = pkg.file_table.id_to_path.keys().collect::<Vec<_>>();
    sorted_file_ids.sort();
    for file_id in sorted_file_ids {
        let path = pkg.file_table.id_to_path[file_id].as_str();
        out.push_str(&format!(
            "file_number {} {}\n",
            file_id,
            quote_file_path(path)
        ));
    }
    if !pkg.file_table.id_to_path.is_empty() {
        out.push('\n');
    }

    for (i, member) in pkg.members.iter().enumerate() {
        match member {
            PackageMember::Function(func) => {
                let is_top = match &pkg.top {
                    Some((top_name, MemberType::Function)) => func.name == top_name.as_str(),
                    _ => false,
                };
                let func_text = override_fn(func, is_top).unwrap_or_else(|| emit_fn(func, is_top));
                out.push_str(&func_text);
            }
            PackageMember::Block(block) => {
                let is_top = match &pkg.top {
                    Some((top_name, MemberType::Block)) => block.name == top_name.as_str(),
                    _ => false,
                };
                // Emit as a block using helper from the parser module.
                let block_text = ir_parser::emit_block(block, is_top);
                out.push_str(&block_text);
            }
        }
        if i < pkg.members.len().saturating_sub(1) {
            out.push_str("\n\n");
        } else {
            out.push('\n');
        }
    }

    out
}

/// Quotes a source path for both XLS (verbatim) and PIR (legacy C escapes).
fn quote_file_path(path: &str) -> String {
    let escaped = escape_xls_ir_string(path);
    if escaped != path && !path.contains('\0') {
        let quoted = format!("\"\"\"{path}\"\"\"");
        let mut bytes = quoted.as_bytes()[3..].iter();
        // The XLS lexer skips the byte after a backslash and stops at the
        // first unescaped delimiter, including one spanning the path's end.
        while let Some(&byte) = bytes.next() {
            if byte == b'\\' {
                bytes.next();
            } else if byte == b'"' && bytes.as_slice().starts_with(b"\"\"") {
                if bytes.len() == 2 {
                    return quoted;
                }
                break;
            }
        }
    }
    // Ordinary paths and paths without a verbatim spelling use PIR's
    // original representation.
    format!("\"{escaped}\"")
}

/// Escapes a UTF-8 string for an XLS IR double-quoted string literal.
pub(crate) fn escape_xls_ir_string(value: &str) -> String {
    let mut escaped = String::new();
    for c in value.chars() {
        match c {
            '\x07' => escaped.push_str("\\a"),
            '\x08' => escaped.push_str("\\b"),
            '\x0c' => escaped.push_str("\\f"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            '\x0b' => escaped.push_str("\\v"),
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            c if c.is_ascii_control() => escaped.push_str(&format!("\\{:03o}", c as u32)),
            _ => escaped.push(c),
        }
    }
    escaped
}

/// Emits a function as text, allowing an optional end-of-line comment per node.
/// The comment is produced by `comment_fn` given the function and the node ref.
pub fn emit_fn_with_node_comments<F>(func: &Fn, mut comment_fn: F) -> String
where
    F: FnMut(&Fn, NodeRef) -> Option<String>,
{
    let params_str = func
        .param_nodes()
        .map(|p| format!("{}: {} id={}", p.param_name(), p.ty, p.text_id))
        .collect::<Vec<String>>()
        .join(", ");
    let return_type_str = func.ret_ty.to_string();
    let mut out = String::new();
    out.push_str(&format!(
        "fn {}({}) -> {} {{\n",
        func.name, params_str, return_type_str
    ));

    for (i, _node) in func.nodes.iter().enumerate() {
        let node_ref = NodeRef { index: i };
        let comment = comment_fn(func, node_ref);
        append_emitted_node_line(&mut out, func, node_ref, comment);
    }
    out.push('}');
    out
}

/// Convenience: Emits a function with a human-readable position comment per
/// node, if `pos` exists. The comment lists humanized positions (file:line:col)
/// space-separated.
pub fn emit_fn_with_human_pos_comments(func: &Fn, file_table: &FileTable) -> String {
    emit_fn_with_node_comments(func, |f, nr| {
        let node = f.get_node(nr);
        match &node.pos {
            Some(pos_list) if !pos_list.is_empty() => {
                let parts: Vec<String> = pos_list
                    .iter()
                    .filter_map(|p| p.to_human_string(file_table))
                    .collect();
                if parts.is_empty() {
                    None
                } else {
                    Some(parts.join(" "))
                }
            }
            _ => None,
        }
    })
}

#[derive(Debug, Clone)]
pub struct FileTable {
    pub id_to_path: HashMap<usize, String>,
}

impl FileTable {
    pub fn new() -> Self {
        Self {
            id_to_path: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Pos {
    pub fileno: usize,
    pub lineno: usize,
    pub colno: usize,
}

impl Pos {
    pub fn to_human_string(&self, file_table: &FileTable) -> Option<String> {
        let path = file_table.id_to_path.get(&self.fileno)?;
        Some(format!("{}:{}:{}", path, self.lineno + 1, self.colno + 1))
    }
}

pub type PosData = Vec<Pos>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MemberType {
    Function,
    Block,
}

/// Textual IR to produce at a tool boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrFormat {
    /// Preserve PIR extension operations and declarations.
    Pir,
    /// Emit upstream XLS IR using the selected extension lowering.
    XlsCompatible {
        extension_lowering: ExtensionLowering,
    },
}

/// How to represent PIR extension operations in upstream XLS IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtensionLowering {
    /// Expand each operation into ordinary XLS nodes.
    Desugar,
    /// Call generated FFI helpers so PIR can recover the operations after XLS
    /// optimization.
    AsFfi,
}

impl IrFormat {
    /// XLS-compatible output with inline expansion of extension operations.
    pub const XLS_COMPATIBLE: Self = Self::XlsCompatible {
        extension_lowering: ExtensionLowering::Desugar,
    };

    /// XLS-compatible output with recoverable extension operations.
    pub const XLS_COMPATIBLE_WITH_FFI: Self = Self::XlsCompatible {
        extension_lowering: ExtensionLowering::AsFfi,
    };
}

#[derive(Debug, Clone)]
pub struct Package {
    pub name: String,
    pub file_table: FileTable,
    pub members: Vec<PackageMember>,
    pub top: Option<(String, MemberType)>,
}

#[derive(Debug, Clone)]
pub enum PackageMember {
    Function(Fn),
    Block(Block),
}

impl PackageMember {
    /// Rejects four-state nets before handing a member to a two-state backend.
    pub fn reject_inouts(&self, backend: &str) -> Result<(), String> {
        match self {
            Self::Function(f) => f.reject_inouts(backend),
            Self::Block(block) => block.reject_inouts(backend),
        }
    }

    /// Returns the shared graph without treating blocks as functions.
    pub fn graph(&self) -> &NodeGraph {
        match self {
            Self::Function(function) => &function.graph,
            Self::Block(block) => &block.graph,
        }
    }

    /// Returns the shared graph for interface-independent node operations.
    pub fn graph_mut(&mut self) -> &mut NodeGraph {
        match self {
            Self::Function(function) => &mut function.graph,
            Self::Block(block) => &mut block.graph,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Register {
    pub name: String,
    pub ty: Type,
    pub reset_value: Option<IrValue>,
}

/// A named port on an external module whose implementation is opaque to PIR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OpaqueExternPort {
    pub name: String,
    pub kind: OpaqueExternPortKind,
}

/// The role and, for data ports, the PIR type of an opaque external pin.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpaqueExternPortKind {
    Clock,
    Input(Type),
    Output(Type),
    Inout(Type),
}

/// Describes how a block instance is modeled and emitted.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum InstantiationKind {
    Block,
    Extern,
    /// Uses a package block for behavior and an external module for RTL.
    BehavioralExternBlock {
        module_name: String,
        /// Named overrides as decoded SystemVerilog expression text.
        parameters: BTreeMap<String, String>,
        /// Named input connections to cast to SystemVerilog typedefs.
        input_casts: BTreeMap<String, String>,
    },
    /// Supplies an inline interface to a separately implemented RTL module.
    OpaqueExternBlock {
        ports: Vec<OpaqueExternPort>,
        /// Named overrides as decoded SystemVerilog expression text.
        parameters: BTreeMap<String, String>,
        /// Named input connections to cast to SystemVerilog typedefs.
        input_casts: BTreeMap<String, String>,
    },
}

/// Checks parameter names and nonempty expressions without interpreting HDL.
pub(crate) fn validate_extern_block_parameters(
    instance_name: &str,
    parameters: &BTreeMap<String, String>,
) -> Result<(), String> {
    for (name, value) in parameters {
        if !crate::ir_utils::is_valid_identifier_name(name) {
            return Err(format!(
                "extern block instance '{instance_name}' has an invalid parameter name '{name}'"
            ));
        }
        if value.trim().is_empty() {
            return Err(format!(
                "extern block instance '{instance_name}' requires a nonempty SystemVerilog expression for parameter '{name}'"
            ));
        }
    }
    Ok(())
}

/// Checks that an external input can supply an expression for a named SV cast.
pub(crate) fn validate_extern_block_input_cast(
    instance_name: &str,
    port_name: &str,
    input_type: &Type,
    sv_type: &str,
) -> Result<(), String> {
    if input_type.checked_bit_count() == Some(0) {
        return Err(format!(
            "extern block instance '{instance_name}' cannot cast zero-width input '{port_name}'"
        ));
    }
    let valid_identifier = xlsynth_vast::is_system_verilog_simple_identifier;
    let valid_type = match sv_type.split_once("::") {
        Some((package, name)) => valid_identifier(package) && valid_identifier(name),
        None => valid_identifier(sv_type),
    };
    if !valid_type {
        return Err(format!(
            "extern block instance '{instance_name}' input cast for port '{port_name}' requires a SystemVerilog type name, got '{sv_type}'"
        ));
    }
    Ok(())
}

/// Prints named strings using PIR string escaping and lexical key order.
pub(crate) fn format_extern_block_string_map(values: &BTreeMap<String, String>) -> String {
    let entries = values
        .iter()
        .map(|(name, value)| format!("{name}:\"{}\"", escape_xls_ir_string(value)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{{{entries}}}")
}

impl InstantiationKind {
    /// Returns whether the instance references a block in the package.
    pub fn is_block(&self) -> bool {
        matches!(self, Self::Block | Self::BehavioralExternBlock { .. })
    }

    /// Returns whether the instance emits a separately supplied RTL module.
    pub fn is_external_block(&self) -> bool {
        matches!(
            self,
            Self::BehavioralExternBlock { .. } | Self::OpaqueExternBlock { .. }
        )
    }
}

/// A named hardware instance scoped to its parent block.
#[derive(Debug, Clone)]
pub struct Instantiation {
    pub name: String,
    /// Explicit name at the source instantiation site. Unrolled replicas can
    /// share a source name while their concrete names remain distinct.
    pub source_name: Option<String>,
    /// Zero-based iteration ordinals, outermost first. Absent outside unrolled
    /// loops.
    pub source_replica_index: Option<Vec<usize>>,
    /// Referenced block or foreign function, or the module name of an opaque
    /// extern.
    pub block: String,
    pub kind: InstantiationKind,
}

impl Instantiation {
    pub(crate) fn validate_source_site(&self) -> Result<(), String> {
        if let Some(name) = &self.source_name {
            if !self.kind.is_block() {
                return Err(format!(
                    "source_name requires a modeled block instantiation, got '{}'",
                    self.name
                ));
            }
            if !crate::ir_builder::is_valid_identifier(name) {
                return Err(format!(
                    "invalid source_name '{name}' for instantiation '{}'",
                    self.name
                ));
            }
        }
        if let Some(index) = &self.source_replica_index {
            if self.source_name.is_none() {
                return Err(format!(
                    "source_replica_index requires a source_name on '{}'",
                    self.name
                ));
            }
            if index.is_empty() {
                return Err(format!("empty source_replica_index on '{}'", self.name));
            }
        }
        Ok(())
    }

    /// Returns the package block expanded by graph-based analysis.
    pub fn referenced_block(&self) -> Option<&str> {
        self.kind.is_block().then_some(self.block.as_str())
    }

    /// Returns the module name used for an ordinary or external block instance.
    pub fn rtl_module_name(&self) -> Option<&str> {
        match &self.kind {
            InstantiationKind::Block | InstantiationKind::OpaqueExternBlock { .. } => {
                Some(self.block.as_str())
            }
            InstantiationKind::BehavioralExternBlock { module_name, .. } => Some(module_name),
            InstantiationKind::Extern => None,
        }
    }
}

impl Package {
    /// Reports PIR-only operations and declarations that upstream XLS cannot
    /// parse.
    pub fn uses_pir_extensions(&self) -> bool {
        self.members.iter().any(|member| {
            let block_uses_extensions = match member {
                PackageMember::Block(block) => {
                    !block.inout_nets.is_empty()
                        || block.source_block().is_some()
                        || block.instantiations.iter().any(|instance| {
                            instance.source_name.is_some() || instance.kind.is_external_block()
                        })
                }
                PackageMember::Function(_) => false,
            };
            block_uses_extensions
                || member
                    .graph()
                    .nodes
                    .iter()
                    .any(|node| node.payload.is_extension_op())
        })
    }

    /// Gets the explicitly named function, reporting an error if it is absent.
    pub fn get_named_or_top_or_sole_fn(&self, name: &str) -> Result<&Fn, String> {
        self.get_fn(name)
            .ok_or_else(|| format!("function {name:?} not found in package"))
    }

    /// Gets the package top function or its sole function when no top is set.
    pub fn get_top_or_sole_fn(&self) -> Result<&Fn, String> {
        match &self.top {
            Some((name, MemberType::Function)) => self
                .get_fn(name)
                .ok_or_else(|| format!("top function {name:?} not found in package")),
            Some((name, MemberType::Block)) => Err(format!(
                "package top {name:?} is a block; select a function explicitly"
            )),
            None => {
                let mut functions = self.members.iter().filter_map(|member| match member {
                    PackageMember::Function(function) => Some(function),
                    PackageMember::Block(_) => None,
                });
                match (functions.next(), functions.next()) {
                    (Some(function), None) => Ok(function),
                    (None, _) => Err("package has no functions".to_string()),
                    (Some(_), Some(_)) => {
                        Err("package has multiple functions; select one explicitly".to_string())
                    }
                }
            }
        }
    }

    /// Sets the package top to the given function name, if it exists.
    pub fn set_top_fn(&mut self, name: &str) -> Result<(), String> {
        let exists = self.members.iter().any(|m| match m {
            PackageMember::Function(f) => f.name == name,
            _ => false,
        });
        if exists {
            self.top = Some((name.to_string(), MemberType::Function));
            Ok(())
        } else {
            Err(format!("set_top_fn: function '{}' not found", name))
        }
    }

    /// Sets the package top to the given block name, if it exists.
    pub fn set_top_block(&mut self, name: &str) -> Result<(), String> {
        let exists = self.members.iter().any(|m| match m {
            PackageMember::Block(block) => block.name == name,
            _ => false,
        });
        if exists {
            self.top = Some((name.to_string(), MemberType::Block));
            Ok(())
        } else {
            Err(format!("set_top_block: block '{}' not found", name))
        }
    }

    pub fn get_top_fn(&self) -> Option<&Fn> {
        match &self.top {
            Some((_, MemberType::Block)) => None,
            Some((name, MemberType::Function)) => self
                .members
                .iter()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    PackageMember::Block(_) => None,
                })
                .find(|f| f.name == *name),
            None => self
                .members
                .iter()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    PackageMember::Block(_) => None,
                })
                .next(),
        }
    }

    pub fn get_top_fn_mut(&mut self) -> Option<&mut Fn> {
        match &mut self.top {
            Some((_, MemberType::Block)) => None,
            Some((name, MemberType::Function)) => self
                .members
                .iter_mut()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    PackageMember::Block(_) => None,
                })
                .find(|f| f.name == *name),
            None => self
                .members
                .iter_mut()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    PackageMember::Block(_) => None,
                })
                .next(),
        }
    }

    pub fn get_top_block(&self) -> Option<&Block> {
        match &self.top {
            Some((_, MemberType::Function)) => None,
            Some((name, MemberType::Block)) => self
                .members
                .iter()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => None,
                    PackageMember::Block(block) => {
                        if block.name == *name {
                            Some(block)
                        } else {
                            None
                        }
                    }
                })
                .next(),
            None => self
                .members
                .iter()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => None,
                    PackageMember::Block(block) => Some(block),
                })
                .next(),
        }
    }

    pub fn get_top_block_mut(&mut self) -> Option<&mut Block> {
        match &mut self.top {
            Some((_, MemberType::Function)) => None,
            Some((name, MemberType::Block)) => self
                .members
                .iter_mut()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => None,
                    PackageMember::Block(block) => {
                        if block.name == *name {
                            Some(block)
                        } else {
                            None
                        }
                    }
                })
                .next(),
            None => self
                .members
                .iter_mut()
                .filter_map(|m| match m {
                    PackageMember::Function(f) => None,
                    PackageMember::Block(block) => Some(block),
                })
                .next(),
        }
    }
    pub fn get_fn(&self, name: &str) -> Option<&Fn> {
        self.members.iter().find_map(|m| match m {
            PackageMember::Function(f) if f.name == name => Some(f),
            PackageMember::Block(_) => None,
            _ => None,
        })
    }

    pub fn get_fn_mut(&mut self, name: &str) -> Option<&mut Fn> {
        self.members.iter_mut().find_map(|m| match m {
            PackageMember::Function(f) if f.name == name => Some(f),
            PackageMember::Block(_) => None,
            _ => None,
        })
    }

    /// Returns the block named `name`.
    pub fn get_block(&self, name: &str) -> Option<&Block> {
        self.members.iter().find_map(|m| match m {
            PackageMember::Block(block) if block.name == name => Some(block),
            _ => None,
        })
    }

    /// Mutable variant of `get_block`.
    pub fn get_block_mut(&mut self, name: &str) -> Option<&mut Block> {
        self.members.iter_mut().find_map(|m| match m {
            PackageMember::Block(block) if block.name == name => Some(block),
            _ => None,
        })
    }

    pub fn for_each_fn_mut<F: FnMut(&mut Fn)>(&mut self, mut f: F) {
        for m in self.members.iter_mut() {
            match m {
                PackageMember::Function(func) => f(func),
                PackageMember::Block(_) => {
                    // Function transforms must not silently rewrite block
                    // interfaces.
                }
            }
        }
    }

    /// Returns the function type (parameter types and return type) for the
    /// function named `name`, if present in the package.
    pub fn get_fn_type(&self, name: &str) -> Option<FunctionType> {
        self.get_fn(name).map(|f| f.get_type())
    }

    /// Replaces the block named `name`, or errors if no such block exists.
    pub fn replace_block(&mut self, name: &str, new_block: Block) -> Result<(), String> {
        if let Some((idx, _)) = self.members.iter().enumerate().find(|(_, m)| match m {
            PackageMember::Block(block) => block.name == name,
            _ => false,
        }) {
            self.members[idx] = PackageMember::Block(new_block);
            Ok(())
        } else {
            Err(format!("replace_block: block '{}' not found", name))
        }
    }
}

impl std::fmt::Display for Package {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Delegate to the canonical package emitter so we don't duplicate the
        // `file_number`/member formatting logic in multiple places.
        write!(
            f,
            "{}",
            emit_package_with_fn_override(self, |_func, _is_top| None)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_parser;
    use crate::ir_utils::operands;

    use pretty_assertions::assert_eq;

    #[test]
    fn modeled_extern_block_uses_pir_extensions_without_inouts() {
        let ir = r#"package modeled_extern

block model() {
}

top block wrapper() {
  instantiation u(block=model, kind=behavioral_extern_block)
}
"#;
        let external = ir_parser::Parser::new(ir)
            .parse_and_validate_package()
            .unwrap();
        assert!(external.uses_pir_extensions());

        let ordinary_ir = ir.replace("kind=behavioral_extern_block", "kind=block");
        let ordinary = ir_parser::Parser::new(&ordinary_ir)
            .parse_and_validate_package()
            .unwrap();
        assert!(!ordinary.uses_pir_extensions());
    }

    #[test]
    fn package_function_lookup_respects_name_and_unambiguous_default() {
        let source = r#"package choices

fn first(x: bits[1] id=1) -> bits[1] { ret first_result: bits[1] = not(x, id=2) }
fn second(y: bits[1] id=3) -> bits[1] { ret second_result: bits[1] = not(y, id=4) }
"#;
        let mut package = ir_parser::Parser::new(source)
            .parse_and_validate_package()
            .unwrap();
        assert_eq!(package.get_top_fn().unwrap().name, "first");
        assert_eq!(
            package.get_top_or_sole_fn().unwrap_err(),
            "package has multiple functions; select one explicitly"
        );
        assert_eq!(
            package.get_named_or_top_or_sole_fn("second").unwrap().name,
            "second"
        );
        assert_eq!(
            package.get_named_or_top_or_sole_fn("missing").unwrap_err(),
            "function \"missing\" not found in package"
        );

        package.top = Some(("first".to_string(), MemberType::Function));
        assert_eq!(package.get_top_or_sole_fn().unwrap().name, "first");
        assert_eq!(
            package.get_named_or_top_or_sole_fn("second").unwrap().name,
            "second"
        );

        package.top = Some(("other".to_string(), MemberType::Block));
        assert_eq!(
            package.get_top_or_sole_fn().unwrap_err(),
            "package top \"other\" is a block; select a function explicitly"
        );
        assert_eq!(
            package.get_named_or_top_or_sole_fn("second").unwrap().name,
            "second"
        );

        package.top = None;
        package.members.pop();
        assert_eq!(package.get_top_or_sole_fn().unwrap().name, "first");
        package.members.clear();
        assert_eq!(
            package.get_top_or_sole_fn().unwrap_err(),
            "package has no functions"
        );
    }

    // -- Helpers
    fn assert_round_trip_fn(ir_text: &str) {
        let mut parser = ir_parser::Parser::new(ir_text);
        let ir_fn = parser.parse_fn().unwrap();
        assert_eq!(ir_fn.to_string(), ir_text);
    }

    fn assert_round_trip_pkg(pkg_text: &str) {
        let mut parser = ir_parser::Parser::new(pkg_text);
        let pkg = parser.parse_and_validate_package().unwrap();
        assert_eq!(pkg.to_string(), pkg_text);
    }

    #[test]
    fn test_node_to_string_with_options_preserves_default_and_supports_inline_literals() {
        let ir_text = r#"fn f(x: bits[8] id=1) -> bits[8] {
  literal.2: bits[8] = literal(value=1, id=2)
  ret add.3: bits[8] = add(x, literal.2, id=3, pos=[(0,0,0)])
}"#;
        let mut parser = ir_parser::Parser::new(ir_text);
        let ir_fn = parser.parse_fn().unwrap();
        let add_node = ir_fn.get_node(NodeRef { index: 3 });

        assert_eq!(
            add_node.to_string(&ir_fn).unwrap(),
            "add.3: bits[8] = add(x, literal.2, id=3, pos=[(0,0,0)])"
        );

        assert_eq!(
            add_node
                .to_string_with_options(
                    &ir_fn,
                    &NodeRenderOptions {
                        typed_operands: true,
                        inline_literals: true,
                        include_id: false,
                        include_pos: false,
                    },
                )
                .unwrap(),
            "add.3: bits[8] = add(x: bits[8], literal.2: bits[8]:0x1)"
        );
    }

    #[test]
    fn params_are_dense_node_refs() {
        let ir_text = r#"fn add(x: bits[8] id=10, y: bits[8] id=20) -> bits[8] {
  ret add.42: bits[8] = add(x, y, id=42)
}"#;
        let mut parser = ir_parser::Parser::new(ir_text);
        let ir_fn = parser.parse_fn().unwrap();

        assert_eq!(ir_fn.params.len(), 2);
        assert_eq!(ir_fn.nodes.len(), 4);

        assert!(matches!(
            ir_fn.get_node(NodeRef { index: 0 }).payload,
            NodePayload::Nil
        ));

        for (ordinal, param) in ir_fn.param_nodes().enumerate() {
            let node_ref = NodeRef { index: ordinal + 1 };
            let node = ir_fn.get_node(node_ref);
            assert_eq!(node.name.as_deref(), Some(param.param_name()));
            assert_eq!(node.ty, param.ty);
            assert_eq!(node.payload, NodePayload::Param);
            assert!(operands(&node.payload).is_empty(), "Param nodes are leaves");
        }

        let add_node_ref = NodeRef {
            index: ir_fn.nodes.len() - 1,
        };
        match ir_fn.get_node(add_node_ref).payload {
            NodePayload::Binop(_, lhs, rhs) => {
                assert_eq!(lhs, NodeRef { index: 1 });
                assert_eq!(rhs, NodeRef { index: 2 });
            }
            ref payload => panic!("expected binop payload, got {:?}", payload),
        }
    }

    #[test]
    fn returning_parameter_uses_explicit_param_node() {
        let ir_text = r#"fn passthrough(x: bits[16] id=7) -> bits[16] {
  ret x: bits[16] = param(name=x, id=7)
}"#;
        let mut parser = ir_parser::Parser::new(ir_text);
        let ir_fn = parser.parse_fn().unwrap();

        // With de-duplication of Param nodes, only the reserved zero node
        // and a single Param remain; the return refers to that same
        // node.
        assert_eq!(ir_fn.nodes.len(), 2);
        assert_eq!(ir_fn.ret_node_ref, Some(NodeRef { index: 1 }));

        let param_node = ir_fn.get_node(NodeRef { index: 1 });
        assert!(matches!(param_node.payload, NodePayload::Param));

        let ret_node = ir_fn.get_node(ir_fn.ret_node_ref.unwrap());
        assert!(matches!(ret_node.payload, NodePayload::Param));

        assert_eq!(ir_fn.to_string(), ir_text);
    }

    #[test]
    fn body_parameter_positions_round_trip() {
        let ir_text = r#"fn select_pair(x: bits[8] id=1, pair: (bits[4], bits[8][2]) id=2) -> (bits[4], bits[8][2]) {
  x: bits[8] = param(name=x, id=1, pos=[(0,0,5)])
  ret pair: (bits[4], bits[8][2]) = param(name=pair, id=2, pos=[(0,0,8), (1,3,4)])
}"#;
        assert_round_trip_fn(ir_text);
        let without_pos = ir_parser::Parser::new_with_options(
            ir_text,
            ir_parser::ParseOptions {
                retain_pos_data: false,
            },
        )
        .parse_fn()
        .unwrap();
        assert_eq!(
            without_pos.to_string(),
            r#"fn select_pair(x: bits[8] id=1, pair: (bits[4], bits[8][2]) id=2) -> (bits[4], bits[8][2]) {
  ret pair: (bits[4], bits[8][2]) = param(name=pair, id=2)
}"#
        );
    }

    #[test]
    fn test_round_trip_and_gate_ir() {
        let ir_text = r#"fn do_and(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  ret and.3: bits[1] = and(a, b, id=3)
}"#;
        assert_round_trip_fn(ir_text);
    }

    #[test]
    fn test_round_trip_multidim_array_ir() {
        let ir_text = r#"fn f() -> bits[32][2][3][1] {
  ret literal.1: bits[32][2][3][1] = literal(value=[[[0, 1], [2, 3], [4, 5]]], id=1)
}"#;
        assert_round_trip_fn(ir_text);
    }
    #[test]
    fn test_invoke_round_trip() {
        let ir_text = r#"fn f(x: bits[8] id=1) -> bits[8] {
  ret r: bits[8] = invoke(x, to_apply=g, id=2)
}"#;
        assert_round_trip_fn(ir_text);
    }

    #[test]
    fn test_invoke_no_operands_round_trip() {
        let ir_text = r#"fn f() -> bits[8] {
  ret r: bits[8] = invoke(to_apply=g, id=1)
}"#;
        assert_round_trip_fn(ir_text);
    }

    #[test]
    fn test_round_trip_nil_tuple_return_formats_as_tuple_id() {
        let ir_text = r#"fn unit() -> () {
  ret tuple.1: () = tuple(id=1)
}"#;
        assert_round_trip_fn(ir_text);
    }
}
