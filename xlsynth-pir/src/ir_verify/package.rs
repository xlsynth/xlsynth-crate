// SPDX-License-Identifier: Apache-2.0

//! Package-context portions of PIR verification.

use crate::ir_builder::block_cycles::BlockHierarchy;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{
    self, Binop, Block, BlockPort, BlockProvenance, BlockProvenanceKind, Fn, InstantiationKind,
    MemberType, NaryOp, NodeGraph, NodePayload, NodeRef, OpaqueExternPort, OpaqueExternPortKind,
    Package, PackageMember, Type,
};
use crate::ir_deduce::deduce_graph_result_type;
use crate::ir_utils::{direct_function_references, is_valid_identifier_name, operands};

/// Errors that can arise during validation of XLS IR structures.
#[derive(Debug, PartialEq, Eq)]
pub enum ValidationError {
    /// Two package members share the same name.
    DuplicateMemberName(String),
    /// Two blocks name the same source member in their effective provenance
    /// attributes.
    DuplicateBlockProvenance(BlockProvenance),
    /// The `top` attribute references a missing function.
    MissingTop(String),
    /// A node references an undefined operand (index out of bounds).
    OperandOutOfBounds {
        func: String,
        node_index: usize,
        operand: usize,
    },
    /// A node references an operand defined after the node.
    OperandUsesUndefined {
        func: String,
        node_index: usize,
        operand: usize,
    },
    /// A static `bit_slice` selects bits beyond its operand's width.
    BitSliceOutOfBounds {
        func: String,
        node_index: usize,
        start: usize,
        width: usize,
        operand_width: usize,
    },
    /// A function's return node is missing.
    MissingReturnNode(String),
    /// A function's declared return type doesn't match the return node type.
    ReturnTypeMismatch {
        func: String,
        expected: Type,
        actual: Type,
    },
    /// A non-Nil node's textual ID is not unique within its graph.
    DuplicateTextId { func: String, text_id: usize },
    /// The function refers to another function that does not exist in the
    /// package.
    UnknownCallee { func: String, callee: String },
    /// Function references form a recursive call graph, which XLS forbids.
    RecursiveFunctionReference { cycle: Vec<String> },
    /// A standalone-function verification attempted to check an operation
    /// whose contract requires package context.
    RequiresPackageContext {
        func: String,
        node_index: usize,
        op: String,
    },
    /// A register op references a register that does not exist in the block.
    UnknownRegister {
        func: String,
        node_index: usize,
        register: String,
    },
    /// A register op appears in a function (not a block).
    RegisterOpInFunction { func: String, node_index: usize },
    /// A register_write arg type does not match the register type.
    RegisterWriteTypeMismatch {
        func: String,
        node_index: usize,
        register: String,
        expected: Type,
        actual: Type,
    },
    /// A register_write load_enable is not bits[1].
    RegisterWriteLoadEnableTypeMismatch {
        func: String,
        node_index: usize,
        actual: Type,
    },
    /// A register_write reset is not bits[1].
    RegisterWriteResetTypeMismatch {
        func: String,
        node_index: usize,
        actual: Type,
    },
    /// A block's reset metadata does not identify a bits[1] input port.
    InvalidBlockResetPort { block: String, port: String },
    /// A block's declared resources violate a structural invariant.
    BlockInvariantViolation { block: String, reason: String },
    /// A declared register does not have exactly one register_read operation.
    RegisterReadCountMismatch {
        block: String,
        register: String,
        actual: usize,
    },
    /// Register reset values and write reset operands must either both exist or
    /// both be absent.
    RegisterWriteResetPresenceMismatch {
        func: String,
        node_index: usize,
        register: String,
        register_has_reset_value: bool,
        write_has_reset: bool,
    },
    /// Every write to a multiply written register requires a load enable.
    MultipleRegisterWritesRequireLoadEnable {
        block: String,
        node_index: usize,
        register: String,
    },
    /// Every write to a multiply written register must use the same reset.
    MultipleRegisterWritesResetMismatch {
        block: String,
        node_index: usize,
        register: String,
    },
    /// An instantiation op references an unknown instantiation.
    UnknownInstantiation {
        func: String,
        node_index: usize,
        instantiation: String,
    },
    /// An instantiation declaration references a missing or later block.
    InstantiationBlockNotFound {
        func: String,
        instantiation: String,
        block: String,
    },
    /// Two external instances with the same module and overrides use different
    /// models.
    ExternBlockModelConflict {
        module_name: String,
        parameters: BTreeMap<String, String>,
        first_model: String,
        first_instance: String,
        model: String,
        instance: String,
    },
    /// An external instantiation references a function absent from the package.
    InstantiationForeignFunctionNotFound {
        func: String,
        instantiation: String,
        foreign_function: String,
    },
    /// An instantiation op appears in a function (not a block).
    InstantiationOpInFunction { func: String, node_index: usize },
    /// instantiation port name not found on callee block.
    UnknownInstantiationPort {
        func: String,
        node_index: usize,
        instantiation: String,
        port_name: String,
        direction: InstantiationPortDirection,
    },
    /// instantiation port type mismatch with callee port type.
    InstantiationPortTypeMismatch {
        func: String,
        node_index: usize,
        instantiation: String,
        port_name: String,
        direction: InstantiationPortDirection,
        expected: Type,
        actual: Type,
    },
    /// Duplicate instantiation port mapping.
    DuplicateInstantiationPort {
        func: String,
        node_index: usize,
        instantiation: String,
        port_name: String,
        direction: InstantiationPortDirection,
    },
    /// Missing instantiation port mappings.
    MissingInstantiationPorts {
        func: String,
        instantiation: String,
        missing: Vec<String>,
        direction: InstantiationPortDirection,
    },
    /// Bitwise n-ary ops (and/or/xor/nand/nor) must have identical bits-typed
    /// operands.
    NaryBitwiseOperandTypeMismatch { func: String, node_index: usize },
    /// `ext_nary_add` requires all operands to be bits-typed.
    ExtNaryAddOperandTypeMismatch { func: String, node_index: usize },
    /// `ext_nary_add` requires a bits-typed result.
    ExtNaryAddResultTypeMismatch {
        func: String,
        node_index: usize,
        actual: Type,
    },
    /// `ext_mask_low` requires a bits-typed count operand.
    ExtMaskLowCountTypeMismatch { func: String, node_index: usize },
    /// `ext_mask_low` requires a bits-typed result.
    ExtMaskLowResultTypeMismatch {
        func: String,
        node_index: usize,
        actual: Type,
    },
    /// `smulp` and `umulp` require a pair of identically sized bits results.
    PartialProductResultTypeMismatch {
        func: String,
        node_index: usize,
        actual: Type,
    },
    /// Two parameters share the same name within a function.
    DuplicateParamName { func: String, param_name: String },
    /// A signature reference does not point to a parameter node.
    MissingParamNode { func: String, node_ref: NodeRef },
    /// A Param node exists in the node list that does not correspond to any
    /// declared parameter in the function signature.
    ExtraParamNode { func: String, text_id: usize },
    /// A node name looks like a default textual id (e.g. op.id) but the
    /// operator prefix does not match the node's actual operator.
    NodeNameOpMismatch {
        func: String,
        node_index: usize,
        name: String,
        expected_op: String,
    },
    /// A node name looks like a default textual id (e.g. op.id) but the numeric
    /// suffix does not match the node's text id.
    NodeNameIdSuffixMismatch {
        func: String,
        node_index: usize,
        name: String,
        expected_id: usize,
    },
    /// A node's declared type does not match the type deduced from its
    /// operator and operand types.
    NodeTypeMismatch {
        func: String,
        node_index: usize,
        deduced: Type,
        actual: Type,
    },
    /// Type deduction failed for a node due to an internal error.
    TypeDeductionFailure {
        func: String,
        node_index: usize,
        reason: String,
    },
    /// An XLS node-level semantic constraint was not satisfied.
    NodeSemanticViolation {
        func: String,
        node_index: usize,
        reason: String,
    },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValidationError::BlockInvariantViolation { block, reason } => {
                write!(f, "block '{block}' violates a resource invariant: {reason}")
            }
            ValidationError::DuplicateMemberName(name) => {
                write!(f, "duplicate member name '{}'", name)
            }
            ValidationError::DuplicateBlockProvenance(provenance) => {
                let kind = match provenance.kind {
                    BlockProvenanceKind::Proc => "proc",
                    BlockProvenanceKind::Function => "function",
                };
                write!(
                    f,
                    "multiple blocks have the same provenance: {kind} {:?}",
                    provenance.name
                )
            }
            ValidationError::MissingTop(name) => {
                write!(f, "top member '{}' not found", name)
            }
            ValidationError::OperandOutOfBounds {
                func,
                node_index,
                operand,
            } => {
                write!(
                    f,
                    "function '{}' node {} references operand {} out of bounds",
                    func, node_index, operand
                )
            }
            ValidationError::OperandUsesUndefined {
                func,
                node_index,
                operand,
            } => {
                write!(
                    f,
                    "function '{}' node {} uses operand {} before definition",
                    func, node_index, operand
                )
            }
            ValidationError::BitSliceOutOfBounds {
                func,
                node_index,
                start,
                width,
                operand_width,
            } => {
                write!(
                    f,
                    "function '{}' node {} bit_slice start {} + width {} exceeds operand width {}",
                    func, node_index, start, width, operand_width
                )
            }
            ValidationError::MissingReturnNode(func) => {
                write!(f, "function '{}' missing return node", func)
            }
            ValidationError::ReturnTypeMismatch {
                func,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' return type mismatch: expected {}, got {}",
                    func, expected, actual
                )
            }
            ValidationError::DuplicateTextId { func, text_id } => {
                write!(f, "function '{}' has duplicate text id {}", func, text_id)
            }
            ValidationError::UnknownCallee { func, callee } => {
                write!(
                    f,
                    "function '{}' references undefined callee '{}'",
                    func, callee
                )
            }
            ValidationError::RecursiveFunctionReference { cycle } => {
                write!(
                    f,
                    "recursive function references are not valid XLS IR: {}",
                    cycle.join(" -> ")
                )
            }
            ValidationError::RequiresPackageContext {
                func,
                node_index,
                op,
            } => {
                write!(
                    f,
                    "function '{}' node {} operation '{}' requires package context for verification",
                    func, node_index, op
                )
            }
            ValidationError::UnknownRegister {
                func,
                node_index,
                register,
            } => {
                write!(
                    f,
                    "function '{}' node {} references unknown register '{}'",
                    func, node_index, register
                )
            }
            ValidationError::RegisterOpInFunction { func, node_index } => {
                write!(
                    f,
                    "function '{}' node {} uses register op outside a block",
                    func, node_index
                )
            }
            ValidationError::RegisterWriteTypeMismatch {
                func,
                node_index,
                register,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} register '{}' type mismatch: expected {} got {}",
                    func, node_index, register, expected, actual
                )
            }
            ValidationError::RegisterWriteLoadEnableTypeMismatch {
                func,
                node_index,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} register_write load_enable type mismatch: expected bits[1] got {}",
                    func, node_index, actual
                )
            }
            ValidationError::RegisterWriteResetTypeMismatch {
                func,
                node_index,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} register_write reset type mismatch: expected bits[1] got {}",
                    func, node_index, actual
                )
            }
            ValidationError::InvalidBlockResetPort { block, port } => {
                write!(
                    f,
                    "block '{}' reset port '{}' must be a declared bits[1] input",
                    block, port
                )
            }
            ValidationError::RegisterReadCountMismatch {
                block,
                register,
                actual,
            } => {
                write!(
                    f,
                    "block '{}' register '{}' requires exactly one register_read, found {}",
                    block, register, actual
                )
            }
            ValidationError::RegisterWriteResetPresenceMismatch {
                func,
                node_index,
                register,
                register_has_reset_value,
                write_has_reset,
            } => {
                write!(
                    f,
                    "block '{}' node {} register '{}' reset value presence ({}) does not match register_write reset operand presence ({})",
                    func, node_index, register, register_has_reset_value, write_has_reset
                )
            }
            ValidationError::MultipleRegisterWritesRequireLoadEnable {
                block,
                node_index,
                register,
            } => {
                write!(
                    f,
                    "block '{}' node {} register '{}' has multiple writes but this register_write has no load_enable",
                    block, node_index, register
                )
            }
            ValidationError::MultipleRegisterWritesResetMismatch {
                block,
                node_index,
                register,
            } => {
                write!(
                    f,
                    "block '{}' node {} register '{}' has multiple writes with different reset operands",
                    block, node_index, register
                )
            }
            ValidationError::UnknownInstantiation {
                func,
                node_index,
                instantiation,
            } => {
                write!(
                    f,
                    "function '{}' node {} references unknown instantiation '{}'",
                    func, node_index, instantiation
                )
            }
            ValidationError::InstantiationBlockNotFound {
                func,
                instantiation,
                block,
            } => {
                write!(
                    f,
                    "function '{}' instantiation '{}' references missing block '{}'",
                    func, instantiation, block
                )
            }
            ValidationError::ExternBlockModelConflict {
                module_name,
                parameters,
                first_model,
                first_instance,
                model,
                instance,
            } => {
                write!(f, "external module '{module_name}'")?;
                if !parameters.is_empty() {
                    write!(
                        f,
                        " with parameter overrides {}",
                        ir::format_extern_block_string_map(parameters)
                    )?;
                }
                write!(
                    f,
                    " uses behavioral model '{first_model}' in \
                     instance '{first_instance}' and conflicting model '{model}' in instance '{instance}'"
                )
            }
            ValidationError::InstantiationForeignFunctionNotFound {
                func,
                instantiation,
                foreign_function,
            } => {
                write!(
                    f,
                    "function '{}' external instantiation '{}' references missing foreign function '{}'",
                    func, instantiation, foreign_function
                )
            }
            ValidationError::InstantiationOpInFunction { func, node_index } => {
                write!(
                    f,
                    "function '{}' node {} uses instantiation op outside a block",
                    func, node_index
                )
            }
            ValidationError::UnknownInstantiationPort {
                func,
                node_index,
                instantiation,
                port_name,
                direction,
            } => {
                write!(
                    f,
                    "function '{}' node {} instantiation '{}' {} port '{}' not found",
                    func, node_index, instantiation, direction, port_name
                )
            }
            ValidationError::InstantiationPortTypeMismatch {
                func,
                node_index,
                instantiation,
                port_name,
                direction,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} instantiation '{}' {} '{}' type mismatch: expected {} got {}",
                    func, node_index, instantiation, direction, port_name, expected, actual
                )
            }
            ValidationError::DuplicateInstantiationPort {
                func,
                node_index,
                instantiation,
                port_name,
                direction,
            } => {
                write!(
                    f,
                    "function '{}' node {} instantiation '{}' {} '{}' mapped multiple times",
                    func, node_index, instantiation, direction, port_name
                )
            }
            ValidationError::MissingInstantiationPorts {
                func,
                instantiation,
                missing,
                direction,
            } => {
                write!(
                    f,
                    "function '{}' instantiation '{}' missing {} ports: {:?}",
                    func, instantiation, direction, missing
                )
            }
            ValidationError::NaryBitwiseOperandTypeMismatch { func, node_index } => {
                write!(
                    f,
                    "function '{}' node {} has mismatched operand types for bitwise n-ary op",
                    func, node_index
                )
            }
            ValidationError::ExtNaryAddOperandTypeMismatch { func, node_index } => {
                write!(
                    f,
                    "function '{}' node {} ext_nary_add requires bits operands",
                    func, node_index
                )
            }
            ValidationError::ExtNaryAddResultTypeMismatch {
                func,
                node_index,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} ext_nary_add requires bits result type, got {}",
                    func, node_index, actual
                )
            }
            ValidationError::ExtMaskLowCountTypeMismatch { func, node_index } => {
                write!(
                    f,
                    "function '{}' node {} ext_mask_low requires bits count operand",
                    func, node_index
                )
            }
            ValidationError::ExtMaskLowResultTypeMismatch {
                func,
                node_index,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} ext_mask_low requires bits result type, got {}",
                    func, node_index, actual
                )
            }
            ValidationError::PartialProductResultTypeMismatch {
                func,
                node_index,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} partial-product result must be (bits[N], bits[N]); got {}",
                    func, node_index, actual
                )
            }
            ValidationError::DuplicateParamName { func, param_name } => {
                write!(
                    f,
                    "function '{}' has duplicate param name '{}'",
                    func, param_name
                )
            }
            ValidationError::MissingParamNode { func, node_ref } => {
                write!(
                    f,
                    "function '{}' signature references missing parameter node {}",
                    func, node_ref.index
                )
            }
            ValidationError::ExtraParamNode { func, text_id } => {
                write!(
                    f,
                    "function '{}' has Param node with id {} not declared in signature",
                    func, text_id
                )
            }
            ValidationError::NodeNameOpMismatch {
                func,
                node_index,
                name,
                expected_op,
            } => {
                write!(
                    f,
                    "function '{}' node {} name '{}' operator prefix does not match op '{}'",
                    func, node_index, name, expected_op
                )
            }
            ValidationError::NodeNameIdSuffixMismatch {
                func,
                node_index,
                name,
                expected_id,
            } => {
                write!(
                    f,
                    "function '{}' node {} name '{}' id suffix does not match text id {}",
                    func, node_index, name, expected_id
                )
            }
            ValidationError::NodeTypeMismatch {
                func,
                node_index,
                deduced,
                actual,
            } => {
                write!(
                    f,
                    "function '{}' node {} type mismatch: deduced {} vs actual {}",
                    func, node_index, deduced, actual
                )
            }
            ValidationError::TypeDeductionFailure {
                func,
                node_index,
                reason,
            } => {
                write!(
                    f,
                    "function '{}' node {} type deduction failed: {}",
                    func, node_index, reason
                )
            }
            ValidationError::NodeSemanticViolation {
                func,
                node_index,
                reason,
            } => {
                write!(
                    f,
                    "function '{}' node {} violates XLS node semantics: {}",
                    func, node_index, reason
                )
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Named data ports and the required coverage of their input/output bindings.
struct InstantiationInfo {
    input_types: BTreeMap<String, Type>,
    output_types: BTreeMap<String, Type>,
    require_complete_mapping: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstantiationPortDirection {
    Input,
    Output,
}

impl std::fmt::Display for InstantiationPortDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstantiationPortDirection::Input => write!(f, "input"),
            InstantiationPortDirection::Output => write!(f, "output"),
        }
    }
}

/// Verifies package members, their references, and block hierarchy invariants.
///
/// Member names must be unique within each kind, and a declared top must
/// resolve to a member of that kind. Blocks may omit provenance. Among blocks
/// that declare it, each effective source name and kind must be unique.
/// External instances of an RTL module with identical overrides must refer
/// to the same model block.
pub fn validate_package(p: &Package) -> Result<(), ValidationError> {
    verify_package_structure(p)?;
    verify_cycles_in_hierarchies_with_inouts(p)
}

/// Verifies the given functions as a package with no blocks or declared top.
/// Checks run in the same order as [`super::verify_package`] on that package.
/// Signatures are checked in the supplied order, then bodies in that order.
/// This lets calls refer to later functions.
pub fn verify_functions(ordered: &[&Fn]) -> Result<(), Box<ValidationError>> {
    let mut functions = HashMap::new();
    for &f in ordered {
        if functions.insert(f.name.as_str(), f).is_some() {
            return Err(Box::new(ValidationError::DuplicateMemberName(
                f.name.clone(),
            )));
        }
    }
    // Validate even forward callees before using the verified lookup.
    for &f in ordered {
        validate_fn_signature(f)?;
    }
    let resolve = |name: &str| functions.get(name).copied();
    let lookup = CalleeLookup::Verified(&resolve);
    for &f in ordered {
        validate_fn_body_with(f, Some(lookup))?;
    }
    validate_function_call_graph(ordered.iter().copied(), &functions)?;
    validate_text_ids(ordered.iter().map(|f| &f.graph))
}

/// Checks all package invariants except hierarchical cycle analysis, which
/// can use more precise dependencies after function calls are inlined.
pub(crate) fn verify_package_structure(p: &Package) -> Result<(), ValidationError> {
    let mut names = HashSet::<(String, MemberType)>::new();
    let mut functions = HashMap::new();
    let mut provenances = HashSet::new();
    for member in &p.members {
        let (name, member_type) = match member {
            PackageMember::Function(f) => {
                functions.insert(f.name.as_str(), f);
                (f.name.clone(), MemberType::Function)
            }
            PackageMember::Block(block) => {
                let provenance = crate::ir_parser::block_provenance(block).map_err(|error| {
                    ValidationError::BlockInvariantViolation {
                        block: block.name.clone(),
                        reason: error.to_string(),
                    }
                })?;
                if let Some(duplicate) = provenance.and_then(|p| provenances.replace(p)) {
                    return Err(ValidationError::DuplicateBlockProvenance(duplicate));
                }
                (block.name.clone(), MemberType::Block)
            }
        };
        if !names.insert((name.clone(), member_type)) {
            return Err(ValidationError::DuplicateMemberName(name));
        }
    }

    if let Some(top) = &p.top {
        if !names.contains(top) {
            return Err(ValidationError::MissingTop(top.0.clone()));
        }
    }

    // Forward references can use any function in the package. Check parameter
    // indices before any caller reads them, once for this immutable snapshot.
    let ordered = p.members.iter().filter_map(|member| match member {
        PackageMember::Function(f) => Some(f),
        PackageMember::Block(_) => None,
    });
    for f in ordered.clone() {
        validate_fn_signature(f)?;
    }
    let resolve = |name: &str| functions.get(name).copied();
    let lookup = CalleeLookup::Verified(&resolve);
    for (idx, member) in p.members.iter().enumerate() {
        match member {
            PackageMember::Function(f) => validate_fn_body_with(f, Some(lookup))?,
            PackageMember::Block(block) => validate_block_with(block, p, idx, lookup)?,
        }
    }
    validate_function_call_graph(ordered, &functions)?;
    verify_extern_block_models(&p.members, None)?;
    validate_text_ids(p.members.iter().map(PackageMember::graph)).map_err(|error| *error)
}

fn validate_text_ids<'a>(
    graphs: impl Iterator<Item = &'a NodeGraph>,
) -> Result<(), Box<ValidationError>> {
    let mut seen_ids = HashSet::new();
    for f in graphs {
        for node in &f.nodes {
            if matches!(node.payload, NodePayload::Nil) {
                // The reserved sentinel is not emitted.
                continue;
            }
            if !seen_ids.insert(node.text_id) {
                return Err(Box::new(ValidationError::DuplicateTextId {
                    func: f.name.clone(),
                    text_id: node.text_id,
                }));
            }
        }
    }

    Ok(())
}

/// Tracks the behavioral model assigned to each external module and parameter
/// binding.
#[derive(Default)]
pub(crate) struct ExternModelBindings {
    bindings: HashMap<String, HashMap<BTreeMap<String, String>, (String, String)>>,
}

impl ExternModelBindings {
    /// Indexes external model bindings from an already verified package.
    pub(crate) fn from_package(package: &Package) -> Result<Self, ValidationError> {
        let mut bindings = Self::default();
        for member in &package.members {
            if let PackageMember::Block(block) = member {
                bindings.try_insert_block(block)?;
            }
        }
        Ok(bindings)
    }

    /// Checks an entire block before committing its new external model
    /// bindings.
    pub(crate) fn try_insert_block(&mut self, block: &Block) -> Result<(), ValidationError> {
        let mut pending: HashMap<String, HashMap<BTreeMap<String, String>, (String, String)>> =
            HashMap::new();
        for inst in &block.instantiations {
            let InstantiationKind::BehavioralExternBlock {
                module_name,
                parameters,
                ..
            } = &inst.kind
            else {
                continue;
            };
            let first = self
                .bindings
                .get(module_name)
                .and_then(|models| models.get(parameters))
                .or_else(|| {
                    pending
                        .get(module_name)
                        .and_then(|models| models.get(parameters))
                });
            if let Some((first_model, first_instance)) = first {
                if first_model != &inst.block {
                    return Err(ValidationError::ExternBlockModelConflict {
                        module_name: module_name.clone(),
                        parameters: parameters.clone(),
                        first_model: first_model.clone(),
                        first_instance: first_instance.clone(),
                        model: inst.block.clone(),
                        instance: format!("{}.{}", block.name, inst.name),
                    });
                }
            } else {
                pending.entry(module_name.clone()).or_default().insert(
                    parameters.clone(),
                    (inst.block.clone(), format!("{}.{}", block.name, inst.name)),
                );
            }
        }
        for (module_name, models) in pending {
            self.bindings.entry(module_name).or_default().extend(models);
        }
        Ok(())
    }
}

/// Checks external module bindings in package order, with an optional block
/// replacing a member or being appended by the block builder.
fn verify_extern_block_models<'a>(
    members: &'a [PackageMember],
    replacement: Option<(usize, &'a Block)>,
) -> Result<(), ValidationError> {
    let blocks = members.iter().enumerate().filter_map(|(index, member)| {
        if let Some((at, block)) = replacement
            && at == index
        {
            return Some(block);
        }
        match member {
            PackageMember::Block(block) => Some(block),
            PackageMember::Function(_) => None,
        }
    });
    let appended = replacement
        .filter(|(index, _)| *index >= members.len())
        .map(|(_, block)| block);
    let mut bindings = ExternModelBindings::default();
    for block in blocks.chain(appended) {
        bindings.try_insert_block(block)?;
    }
    Ok(())
}

/// Checks ordinary dataflow in hierarchies containing inouts after structural
/// verification, reusing each child's ordinary port dependencies.
pub(crate) fn verify_cycles_in_hierarchies_with_inouts(p: &Package) -> Result<(), ValidationError> {
    let mut hierarchy = BlockHierarchy::default();
    let mut with_inouts = HashSet::new();
    for member in &p.members {
        if let PackageMember::Block(block) = member
            && hierarchy_contains_inouts(block, &with_inouts)
        {
            with_inouts.insert(block.name.as_str());
            validate_hierarchical_dataflow(block, p, &mut hierarchy)?;
        }
    }
    Ok(())
}

fn validate_function_call_graph<'a>(
    ordered: impl Iterator<Item = &'a Fn>,
    functions: &HashMap<&str, &Fn>,
) -> Result<(), ValidationError> {
    fn visit(
        functions: &HashMap<&str, &Fn>,
        function: &Fn,
        visited: &mut HashSet<String>,
        active: &mut Vec<String>,
    ) -> Result<(), ValidationError> {
        let function_name = function.name.as_str();
        if let Some(cycle_start) = active.iter().position(|name| name == function_name) {
            let mut cycle = active[cycle_start..].to_vec();
            cycle.push(function_name.to_string());
            return Err(ValidationError::RecursiveFunctionReference { cycle });
        }
        if visited.contains(function_name) {
            return Ok(());
        }
        active.push(function_name.to_string());
        for callee in direct_function_references(function) {
            visit(functions, functions[callee], visited, active)?;
        }
        active.pop();
        visited.insert(function_name.to_string());
        Ok(())
    }

    let mut visited = HashSet::new();
    for function in ordered {
        visit(functions, function, &mut visited, &mut Vec::new())?;
    }
    Ok(())
}

/// Validates a function within the context of its parent package.
pub fn validate_fn(f: &Fn, parent: &Package) -> Result<(), ValidationError> {
    validate_fn_with(
        f,
        Some(CalleeLookup::Unverified(&|name| parent.get_fn(name))),
    )
}

/// Verifies a function whose contract does not depend on other package members.
pub(super) fn validate_standalone_fn(f: &Fn) -> Result<(), ValidationError> {
    validate_fn_with(f, None)
}

pub fn validate_block(
    f: &Block,
    parent: &Package,
    member_index: usize,
) -> Result<(), ValidationError> {
    verify_block_structure_in_package(f, parent, member_index)?;
    let mut with_inouts = HashSet::new();
    if !f.instantiations.is_empty() {
        for member in parent.members.iter().take(member_index) {
            if let PackageMember::Block(prior) = member
                && hierarchy_contains_inouts(prior, &with_inouts)
            {
                with_inouts.insert(prior.name.as_str());
            }
        }
    }
    if hierarchy_contains_inouts(f, &with_inouts) {
        validate_hierarchical_dataflow(f, parent, &mut BlockHierarchy::default())?;
    }
    Ok(())
}

/// Identifies ancestors of inout blocks, including those exposing only ordinary
/// ports.
fn hierarchy_contains_inouts(block: &Block, prior: &HashSet<&str>) -> bool {
    !block.inout_nets.is_empty()
        || block
            .instantiations
            .iter()
            .any(|inst| inst.kind.is_block() && prior.contains(inst.block.as_str()))
}

/// Verifies a block's local invariants against a verified package context.
pub(crate) fn verify_block_structure_in_package(
    f: &Block,
    parent: &Package,
    member_index: usize,
) -> Result<(), ValidationError> {
    validate_block_with(
        f,
        parent,
        member_index,
        CalleeLookup::Unverified(&|name| parent.get_fn(name)),
    )?;
    if f.instantiations
        .iter()
        .any(|inst| matches!(inst.kind, InstantiationKind::BehavioralExternBlock { .. }))
    {
        verify_extern_block_models(&parent.members, Some((member_index, f)))?;
    }
    Ok(())
}

fn validate_block_with(
    f: &Block,
    parent: &Package,
    member_index: usize,
    lookup: CalleeLookup<'_, '_>,
) -> Result<(), ValidationError> {
    let prior_blocks = collect_prior_blocks(parent, member_index);
    validate_block_with_targets(f, &|name| prior_blocks.get(name).copied(), lookup)
}

/// Checks one new block against the blocks and functions visible at its
/// insertion point.
pub(crate) fn validate_block_with_targets<'p>(
    f: &Block,
    get_block: &dyn std::ops::Fn(&str) -> Option<&'p Block>,
    lookup: CalleeLookup<'_, '_>,
) -> Result<(), ValidationError> {
    validate_block_ports(f)?;
    validate_block_resources(f)?;
    for inst in &f.instantiations {
        match &inst.kind {
            InstantiationKind::Block | InstantiationKind::BehavioralExternBlock { .. }
                if get_block(&inst.block).is_none() =>
            {
                return Err(ValidationError::InstantiationBlockNotFound {
                    func: f.name.clone(),
                    instantiation: inst.name.clone(),
                    block: inst.block.clone(),
                });
            }
            InstantiationKind::Extern if lookup.get(&inst.block).is_none() => {
                return Err(ValidationError::InstantiationForeignFunctionNotFound {
                    func: f.name.clone(),
                    instantiation: inst.name.clone(),
                    foreign_function: inst.block.clone(),
                });
            }
            _ => {
                // Opaque targets are inline, and other targets were resolved
                // above.
            }
        }
    }
    let instantiation_info = build_instantiation_info(f, get_block, lookup)?;
    validate_graph_with(
        f,
        Some(lookup),
        |register| {
            f.registers
                .iter()
                .find(|r| r.name == register)
                .map(|r| r.ty.clone())
        },
        Some(&instantiation_info),
        true,
    )?;
    validate_inout_bindings(f, get_block)?;
    validate_block_registers(f)
}

/// Checks ordinary dataflow cycles in a hierarchy containing inout nets.
fn validate_hierarchical_dataflow(
    block: &Block,
    parent: &Package,
    hierarchy: &mut BlockHierarchy,
) -> Result<(), ValidationError> {
    hierarchy
        .summarize(block, parent)
        .map_err(|error| ValidationError::BlockInvariantViolation {
            block: block.name.clone(),
            reason: error.to_string(),
        })
}

fn is_valid_inout_type(ty: &Type) -> bool {
    !ty.contains_token() && ty.checked_bit_count().is_some_and(|width| width != 0)
}

/// Checks the inline interface shared by parsed and built opaque instances.
pub(crate) fn validate_opaque_extern_ports(ports: &[OpaqueExternPort]) -> Result<(), String> {
    let mut names = HashSet::new();
    let mut has_clock = false;
    for port in ports {
        if !is_valid_identifier_name(&port.name) {
            return Err(format!("invalid opaque extern port name '{}'", port.name));
        }
        if !names.insert(port.name.as_str()) {
            return Err(format!("duplicate opaque extern port '{}'", port.name));
        }
        match &port.kind {
            OpaqueExternPortKind::Clock => {
                if has_clock {
                    return Err("an opaque extern block may have only one clock port".to_string());
                }
                has_clock = true;
            }
            OpaqueExternPortKind::Input(ty) | OpaqueExternPortKind::Output(ty) => {
                if ty.checked_bit_count().is_none() {
                    return Err(format!(
                        "opaque extern port '{}' width overflows",
                        port.name
                    ));
                }
            }
            OpaqueExternPortKind::Inout(ty) => {
                if !is_valid_inout_type(ty) {
                    return Err(format!(
                        "opaque extern inout '{}' requires a nonempty, token-free type of representable width",
                        port.name
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Checks declared net types, local drivers, and bindings of all child inouts.
fn validate_inout_bindings<'p>(
    block: &Block,
    get_block: &dyn std::ops::Fn(&str) -> Option<&'p Block>,
) -> Result<(), ValidationError> {
    let error = |reason: String| ValidationError::BlockInvariantViolation {
        block: block.name.clone(),
        reason,
    };
    let nets = crate::inout::InoutNetMap::new(&block.inout_nets).map_err(error)?;
    for net in &block.inout_nets {
        if !is_valid_inout_type(&net.ty) {
            return Err(error(format!(
                "inout net '{}' requires a nonempty, token-free type",
                net.name
            )));
        }
    }

    let mut expected = BTreeMap::new();
    for inst in &block.instantiations {
        if let Some(child_name) = inst.referenced_block() {
            let child = get_block(child_name).expect("child block missing after target validation");
            for port in child.inout_ports() {
                let Some(NodePayload::ExtInoutPort {
                    name, port_type, ..
                }) = child.nodes.get(port.index).map(|node| &node.payload)
                else {
                    return Err(error(format!(
                        "child block '{}' has an invalid inout port reference at index {}",
                        child.name, port.index
                    )));
                };
                expected.insert((inst.name.as_str(), name.as_str()), port_type);
            }
        } else if let InstantiationKind::OpaqueExternBlock { ports, .. } = &inst.kind {
            for port in ports {
                if let OpaqueExternPortKind::Inout(ty) = &port.kind {
                    expected.insert((inst.name.as_str(), port.name.as_str()), ty);
                }
            }
        }
    }
    // Keep the expected endpoints available after a binding, so a duplicate
    // can be distinguished from binding an ordinary port or unknown instance.
    let mut bound = HashSet::new();
    let mut drivers = HashSet::new();
    let mut connections = vec![Vec::new(); block.inout_nets.len()];
    for node in &block.nodes {
        let (binding, actual_type) = match &node.payload {
            NodePayload::ExtInoutPort {
                name,
                net,
                port_type,
                ..
            } => {
                if !is_valid_inout_type(port_type) {
                    return Err(error(format!(
                        "inout port '{name}' requires a nonempty, token-free type"
                    )));
                }
                (net, port_type)
            }
            NodePayload::ExtInoutRead { net } | NodePayload::ExtInoutDrive { net, .. } => {
                let index = nets.index(net).map_err(error)?;
                let def = &nets.nets[index];
                let ty = if let NodePayload::ExtInoutDrive { drive, .. } = &node.payload {
                    if !drivers.insert(net) {
                        return Err(error(format!("duplicate driver for inout net '{net}'")));
                    }
                    block.get_node_ty(*drive)
                } else {
                    &node.ty
                };
                if ty != &def.ty {
                    return Err(error(format!(
                        "{} node {} references net '{net}' of type {}, got {ty}",
                        node.payload.get_operator(),
                        node.text_id,
                        def.ty
                    )));
                }
                connections[index].push(0..def.ty.bit_count());
                continue;
            }
            NodePayload::ExtInstantiationInout {
                instantiation,
                port_name,
                net,
            } => {
                let endpoint = (instantiation.as_str(), port_name.as_str());
                let ty = expected.get(&endpoint).ok_or_else(|| {
                    error(format!(
                        "no block instance inout named {instantiation}.{port_name}"
                    ))
                })?;
                if !bound.insert(endpoint) {
                    return Err(error(format!(
                        "duplicate inout binding {instantiation}.{port_name}"
                    )));
                }
                (net, *ty)
            }
            _ => continue,
        };
        let spans = nets.resolve(binding, actual_type).map_err(|reason| {
            error(format!(
                "{} node {} {reason}",
                node.payload.get_operator(),
                node.text_id
            ))
        })?;
        for span in spans {
            connections[span.net].push(span.net_start..span.net_start + span.width);
        }
    }
    if let Some((inst, pin)) = expected.keys().find(|endpoint| !bound.contains(*endpoint)) {
        return Err(error(format!("missing inout binding {inst}.{pin}")));
    }
    for (net, mut ranges) in block.inout_nets.iter().zip(connections) {
        if ranges.is_empty() {
            return Err(error(format!(
                "inout net '{}' has no connections",
                net.name
            )));
        }
        ranges.sort_unstable_by_key(|r| r.start);
        let width = net.ty.bit_count();
        let mut covered = 0;
        let mut holes = Vec::new();
        for r in ranges.into_iter().chain(std::iter::once(width..width)) {
            if r.start > covered {
                holes.push(format!("[{}:{}]", r.start - 1, covered));
            }
            covered = covered.max(r.end);
        }
        if !holes.is_empty() {
            return Err(error(format!(
                "inout net '{}' has uncovered bits {}",
                net.name,
                holes.join(", ")
            )));
        }
    }
    Ok(())
}

/// Checks declarations before any resolver indexes resources by name.
fn validate_block_resources(block: &Block) -> Result<(), ValidationError> {
    let violation = |reason| ValidationError::BlockInvariantViolation {
        block: block.name.clone(),
        reason,
    };
    let has_clock = block.clock_port_name().is_some();
    if !block.registers.is_empty() && !has_clock {
        return Err(violation("registers require a clock port".to_string()));
    }
    let mut names = HashSet::new();
    for register in &block.registers {
        if !names.insert(register.name.as_str()) {
            return Err(violation(format!("duplicate register '{}'", register.name)));
        }
        if let Some(value) = &register.reset_value {
            if value.type_() != register.ty {
                return Err(violation(format!(
                    "reset value for register '{}' has type {}, expected {}",
                    register.name,
                    value.type_(),
                    register.ty
                )));
            }
            if block.reset.is_none() {
                return Err(violation(format!(
                    "register '{}' has a reset value but the block has no reset port",
                    register.name
                )));
            }
        }
    }
    names.clear();
    let mut coordinates = HashSet::new();
    for instance in &block.instantiations {
        if !names.insert(instance.name.as_str()) {
            return Err(violation(format!(
                "duplicate instantiation '{}'",
                instance.name
            )));
        }
        instance.validate_source_site().map_err(violation)?;
        if let Some(site) = instance.source_name.as_deref() {
            let index = instance.source_replica_index.as_deref().unwrap_or_default();
            if !coordinates.insert((site, index)) {
                return Err(violation(format!(
                    "duplicate instance of source_name '{site}' at {index:?}"
                )));
            }
        }
        if instance.kind.is_external_block()
            && let Some(module_name) = instance.rtl_module_name()
            && !is_valid_identifier_name(module_name)
        {
            return Err(violation(format!(
                "extern block instance '{}' has an invalid module name '{}'",
                instance.name, module_name
            )));
        }
        if let InstantiationKind::BehavioralExternBlock { parameters, .. }
        | InstantiationKind::OpaqueExternBlock { parameters, .. } = &instance.kind
        {
            ir::validate_extern_block_parameters(&instance.name, parameters).map_err(violation)?;
        }
        if let InstantiationKind::OpaqueExternBlock { ports, .. } = &instance.kind {
            validate_opaque_extern_ports(ports).map_err(|reason| {
                violation(format!(
                    "opaque extern instance '{}': {reason}",
                    instance.name
                ))
            })?;
            if !has_clock
                && ports
                    .iter()
                    .any(|port| matches!(port.kind, OpaqueExternPortKind::Clock))
            {
                return Err(violation(format!(
                    "clocked opaque extern instance '{}' requires a clock on its parent block",
                    instance.name
                )));
            }
        }
    }
    group_instances_by_source_name(block).map_err(violation)?;
    Ok(())
}

/// All instantiations with the same explicit source name in one parent block.
pub(crate) struct InstanceGroup {
    /// Positions in `Block::instantiations`, in declaration order.
    pub instance_indices: Vec<usize>,
    /// Inferred replica dimensions, outermost first. Empty for a single
    /// instantiation outside an unrolled loop.
    pub shape: Vec<usize>,
}

/// Infer the smallest rectangular grid covering each source site. Distinct
/// coordinates fill the grid exactly when their count matches its volume.
/// An unreplicated site has a single empty coordinate.
pub(crate) fn group_instances_by_source_name(
    block: &Block,
) -> Result<BTreeMap<String, InstanceGroup>, String> {
    let mut groups = BTreeMap::new();
    for (i, instance) in block.instantiations.iter().enumerate() {
        let Some(site) = instance.source_name.as_deref() else {
            continue;
        };
        let index = instance.source_replica_index.as_deref().unwrap_or_default();
        let group = groups
            .entry(site.to_owned())
            .or_insert_with(|| InstanceGroup {
                instance_indices: Vec::new(),
                shape: vec![0; index.len()],
            });
        group.instance_indices.push(i);
        let shape = &mut group.shape;
        if shape.len() != index.len() {
            return Err(format!(
                "inconsistent source_replica_index rank for '{site}': {} and {}",
                shape.len(),
                index.len()
            ));
        }
        for (size, &i) in shape.iter_mut().zip(index) {
            let extent = i
                .checked_add(1)
                .ok_or_else(|| format!("source_replica_index {index:?} overflows for '{site}'"))?;
            *size = (*size).max(extent);
        }
    }
    for (site, group) in &groups {
        let shape = &group.shape;
        let count = shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| format!("replica shape {shape:?} overflows for '{site}'"))?;
        let actual = group.instance_indices.len();
        if actual != count {
            return Err(format!(
                "incomplete replicas of '{site}': expected {count} for shape {shape:?}, got {actual}"
            ));
        }
    }
    Ok(groups)
}

/// Checks that the ordered block interface names each actual port exactly once.
fn validate_block_ports(block: &Block) -> Result<(), ValidationError> {
    let violation = |node_index, reason: String| ValidationError::NodeSemanticViolation {
        func: block.name.clone(),
        node_index,
        reason,
    };
    if !block
        .nodes
        .first()
        .is_some_and(|node| matches!(node.payload, NodePayload::Nil))
    {
        return Err(violation(
            0,
            "block graph must start with a Nil sentinel".to_string(),
        ));
    }
    let mut names = HashSet::new();
    let mut port_nodes = HashSet::new();
    let mut clock_seen = false;
    for port in &block.ports {
        let (name, node_index) = match port {
            BlockPort::Clock(name) => {
                if clock_seen {
                    return Err(violation(
                        0,
                        "block has more than one clock port".to_string(),
                    ));
                }
                clock_seen = true;
                (name.as_str(), 0)
            }
            BlockPort::Input(reference)
            | BlockPort::Output(reference)
            | BlockPort::Inout(reference) => {
                let node = block.nodes.get(reference.index).ok_or_else(|| {
                    violation(
                        reference.index,
                        "block port references a missing node".to_string(),
                    )
                })?;
                let name = match (port, &node.payload) {
                    (BlockPort::Input(_), NodePayload::InputPort { name, .. })
                    | (BlockPort::Output(_), NodePayload::OutputPort { name, .. })
                    | (BlockPort::Inout(_), NodePayload::ExtInoutPort { name, .. }) => name,
                    _ => {
                        return Err(violation(
                            reference.index,
                            "block port direction does not match its node".to_string(),
                        ));
                    }
                };
                if !port_nodes.insert(*reference) {
                    return Err(violation(
                        reference.index,
                        "block port is listed more than once".to_string(),
                    ));
                }
                (name.as_str(), reference.index)
            }
        };
        if name.is_empty() || !names.insert(name) {
            return Err(violation(
                node_index,
                format!("empty or duplicate block port name '{name}'"),
            ));
        }
    }
    for (index, node) in block.nodes.iter().enumerate() {
        match node.payload {
            NodePayload::InputPort { .. }
            | NodePayload::OutputPort { .. }
            | NodePayload::ExtInoutPort { .. } => {
                if !port_nodes.contains(&NodeRef { index }) {
                    return Err(violation(
                        index,
                        "port node is missing from the block interface".to_string(),
                    ));
                }
            }
            NodePayload::Param => {
                return Err(violation(
                    index,
                    "blocks must use input ports, not function parameters".to_string(),
                ));
            }
            _ => {
                // Ordinary graph nodes are not part of the declared interface.
            }
        }
    }
    Ok(())
}

/// Applies the reset and register-write invariants required by XLS blocks.
fn validate_block_registers(f: &Block) -> Result<(), ValidationError> {
    if let Some(reset) = &f.reset {
        let valid_reset = f.input_ports().any(|port| port == reset.port)
            && f.get_node(reset.port).ty == Type::Bits(1);
        if !valid_reset {
            return Err(ValidationError::InvalidBlockResetPort {
                block: f.name.clone(),
                port: f
                    .nodes
                    .get(reset.port.index)
                    .map(|node| {
                        node.name
                            .clone()
                            .unwrap_or_else(|| node.text_id.to_string())
                    })
                    .unwrap_or_else(|| format!("node {}", reset.port.index)),
            });
        }
    }

    let definitions = f
        .registers
        .iter()
        .map(|register| (register.name.as_str(), register))
        .collect::<std::collections::HashMap<_, _>>();
    let mut reads = std::collections::HashMap::<&str, usize>::new();
    let mut writes =
        std::collections::HashMap::<&str, Vec<(usize, Option<NodeRef>, Option<NodeRef>)>>::new();
    for (index, node) in f.nodes.iter().enumerate() {
        match &node.payload {
            NodePayload::RegisterRead { register } => {
                *reads.entry(register).or_default() += 1;
            }
            NodePayload::RegisterWrite {
                register,
                load_enable,
                reset,
                ..
            } => {
                let definition = definitions[register.as_str()];
                if definition.reset_value.is_some() != reset.is_some() {
                    return Err(ValidationError::RegisterWriteResetPresenceMismatch {
                        func: f.name.clone(),
                        node_index: index,
                        register: register.clone(),
                        register_has_reset_value: definition.reset_value.is_some(),
                        write_has_reset: reset.is_some(),
                    });
                }
                writes
                    .entry(register)
                    .or_default()
                    .push((index, *load_enable, *reset));
            }
            _ => {
                // Other operations do not access block register state.
            }
        }
    }

    for register in &f.registers {
        let read_count = reads.get(register.name.as_str()).copied().unwrap_or(0);
        if read_count != 1 {
            return Err(ValidationError::RegisterReadCountMismatch {
                block: f.name.clone(),
                register: register.name.clone(),
                actual: read_count,
            });
        }
        let Some(register_writes) = writes.get(register.name.as_str()) else {
            return Err(ValidationError::BlockInvariantViolation {
                block: f.name.clone(),
                reason: format!("register '{}' has no write", register.name),
            });
        };
        if register_writes.len() > 1 {
            let first_reset = register_writes[0].2;
            for &(node_index, load_enable, reset) in register_writes {
                if load_enable.is_none() {
                    return Err(ValidationError::MultipleRegisterWritesRequireLoadEnable {
                        block: f.name.clone(),
                        node_index,
                        register: register.name.clone(),
                    });
                }
                if reset != first_reset {
                    return Err(ValidationError::MultipleRegisterWritesResetMismatch {
                        block: f.name.clone(),
                        node_index,
                        register: register.name.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Checks the signature before any caller dereferences its parameter nodes.
pub(super) fn validate_fn_signature(f: &Fn) -> Result<(), ValidationError> {
    let invalid_param = |node_index, reason: &str| ValidationError::NodeSemanticViolation {
        func: f.name.clone(),
        node_index,
        reason: reason.to_string(),
    };
    if !f
        .nodes
        .first()
        .is_some_and(|node| matches!(node.payload, NodePayload::Nil))
    {
        return Err(invalid_param(
            0,
            "function graph must start with a Nil sentinel",
        ));
    }
    let mut param_refs = HashSet::new();
    let mut param_names = HashSet::new();
    for &param_ref in &f.params {
        let node = f
            .nodes
            .get(param_ref.index)
            .filter(|node| matches!(node.payload, NodePayload::Param))
            .ok_or_else(|| ValidationError::MissingParamNode {
                func: f.name.clone(),
                node_ref: param_ref,
            })?;
        if !param_refs.insert(param_ref) {
            return Err(invalid_param(
                param_ref.index,
                "parameter reference occurs more than once in the signature",
            ));
        }
        let name = node
            .name
            .as_deref()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| invalid_param(param_ref.index, "parameter node must have a name"))?;
        if !param_names.insert(name) {
            return Err(ValidationError::DuplicateParamName {
                func: f.name.clone(),
                param_name: name.to_string(),
            });
        }
    }
    for (index, node) in f.nodes.iter().enumerate() {
        if matches!(node.payload, NodePayload::Param) && !param_refs.contains(&NodeRef { index }) {
            return Err(ValidationError::ExtraParamNode {
                func: f.name.clone(),
                text_id: node.text_id,
            });
        }
    }
    Ok(())
}

type ResolveCallee<'a, 'pkg> = &'a dyn std::ops::Fn(&str) -> Option<&'pkg Fn>;

/// A verified resolver refers only to functions whose parameter indices have
/// been checked in this package snapshot.
#[derive(Clone, Copy)]
pub(crate) enum CalleeLookup<'a, 'pkg> {
    Verified(ResolveCallee<'a, 'pkg>),
    Unverified(ResolveCallee<'a, 'pkg>),
}

impl<'pkg> CalleeLookup<'_, 'pkg> {
    fn get(self, name: &str) -> Option<&'pkg Fn> {
        match self {
            Self::Verified(resolve) | Self::Unverified(resolve) => resolve(name),
        }
    }
}

/// Verify a function against already available callees, or in isolation.
pub(crate) fn validate_fn_with(
    f: &Fn,
    lookup: Option<CalleeLookup<'_, '_>>,
) -> Result<(), ValidationError> {
    validate_fn_signature(f)?;
    validate_fn_body_with(f, lookup)
}

fn validate_fn_body_with(
    f: &Fn,
    lookup: Option<CalleeLookup<'_, '_>>,
) -> Result<(), ValidationError> {
    validate_graph_with(f, lookup, |_register| None, None, false)?;
    let ret_node_ref = f
        .ret_node_ref
        .ok_or_else(|| ValidationError::MissingReturnNode(f.name.clone()))?;
    let ret_node = f
        .nodes
        .get(ret_node_ref.index)
        .filter(|node| !matches!(node.payload, NodePayload::Nil))
        .ok_or_else(|| ValidationError::MissingReturnNode(f.name.clone()))?;
    if ret_node.ty != f.ret_ty {
        return Err(ValidationError::ReturnTypeMismatch {
            func: f.name.clone(),
            expected: f.ret_ty.clone(),
            actual: ret_node.ty.clone(),
        });
    }

    Ok(())
}

fn validate_graph_with<R>(
    f: &NodeGraph,
    lookup: Option<CalleeLookup<'_, '_>>,
    register_type_resolver: R,
    instantiation_info: Option<&BTreeMap<String, InstantiationInfo>>,
    allow_registers: bool,
) -> Result<(), ValidationError>
where
    R: std::ops::Fn(&str) -> Option<Type>,
{
    // Track IDs of all non-Nil nodes, including parameters.
    let mut seen_text_ids: HashSet<usize> = HashSet::new();
    // A callee may be referenced by many nodes; check its signature only once.
    let mut checked_callees = HashSet::new();
    let mut used_instantiation_inputs: std::collections::HashMap<String, HashSet<String>> =
        std::collections::HashMap::new();
    let mut used_instantiation_outputs: std::collections::HashMap<String, HashSet<String>> =
        std::collections::HashMap::new();
    if let Some(info) = instantiation_info {
        for inst_name in info.keys() {
            used_instantiation_inputs.insert(inst_name.clone(), HashSet::new());
            used_instantiation_outputs.insert(inst_name.clone(), HashSet::new());
        }
    }
    for (i, node) in f.nodes.iter().enumerate() {
        if !matches!(node.payload, NodePayload::Nil) && !seen_text_ids.insert(node.text_id) {
            return Err(ValidationError::DuplicateTextId {
                func: f.name.clone(),
                text_id: node.text_id,
            });
        }
        // Enforce: if a node has a name that looks like a default textual id
        // pattern '<prefix>.<digits>', then '<prefix>' must match the operator
        // and the numeric suffix must match the node's text id. This aligns
        // with external xlsynth verifier expectations and prevents
        // misleading names.
        if let Some(ref name) = node.name {
            if let Some(dot_pos) = name.rfind('.') {
                let (prefix, suffix) = name.split_at(dot_pos);
                let suffix_digits = &suffix[1..]; // skip '.'
                if !suffix_digits.is_empty() && suffix_digits.chars().all(|c| c.is_ascii_digit()) {
                    let op_str = node.payload.get_operator();
                    if prefix != op_str {
                        return Err(ValidationError::NodeNameOpMismatch {
                            func: f.name.clone(),
                            node_index: i,
                            name: name.clone(),
                            expected_op: op_str.to_string(),
                        });
                    }
                    if let Ok(parsed_id) = suffix_digits.parse::<usize>() {
                        if parsed_id != node.text_id {
                            return Err(ValidationError::NodeNameIdSuffixMismatch {
                                func: f.name.clone(),
                                node_index: i,
                                name: name.clone(),
                                expected_id: node.text_id,
                            });
                        }
                    }
                }
            }
        }
        match &node.payload {
            NodePayload::InputPort { .. }
            | NodePayload::OutputPort { .. }
            | NodePayload::ExtInoutPort { .. }
            | NodePayload::ExtInoutRead { .. }
            | NodePayload::ExtInoutDrive { .. }
            | NodePayload::ExtInstantiationInout { .. }
                if !allow_registers =>
            {
                return Err(ValidationError::NodeSemanticViolation {
                    func: f.name.clone(),
                    node_index: i,
                    reason: "port nodes are only permitted in blocks".to_string(),
                });
            }
            _ => {
                // Function signatures and block interfaces are checked by the
                // owner.
            }
        }
        // Ensure all operands refer to already defined nodes.
        for op in operands(&node.payload) {
            if op.index >= f.nodes.len() {
                return Err(ValidationError::OperandOutOfBounds {
                    func: f.name.clone(),
                    node_index: i,
                    operand: op.index,
                });
            }
            if op.index >= i {
                return Err(ValidationError::OperandUsesUndefined {
                    func: f.name.clone(),
                    node_index: i,
                    operand: op.index,
                });
            }
        }

        if let NodePayload::BitSlice { arg, start, width } = &node.payload {
            if let Type::Bits(operand_width) = &f.get_node(*arg).ty {
                let exceeds_operand = start
                    .checked_add(*width)
                    .map_or(true, |end| end > *operand_width);
                if exceeds_operand {
                    return Err(ValidationError::BitSliceOutOfBounds {
                        func: f.name.clone(),
                        node_index: i,
                        start: *start,
                        width: *width,
                        operand_width: *operand_width,
                    });
                }
            }
        }

        // Validate cross-package references.
        match &node.payload {
            NodePayload::Invoke { to_apply, .. } | NodePayload::Map { to_apply, .. } => {
                let Some(lookup) = lookup else {
                    return Err(ValidationError::RequiresPackageContext {
                        func: f.name.clone(),
                        node_index: i,
                        op: node.payload.get_operator().to_string(),
                    });
                };
                let Some(callee) = lookup.get(to_apply) else {
                    return Err(ValidationError::UnknownCallee {
                        func: f.name.clone(),
                        callee: to_apply.clone(),
                    });
                };
                if matches!(lookup, CalleeLookup::Unverified(_))
                    && checked_callees.insert(callee.name.as_str())
                {
                    validate_fn_signature(callee)?;
                }
                let argument_types = match &node.payload {
                    NodePayload::Map { array, .. } => {
                        let Type::Array(ty) = f.get_node_ty(*array) else {
                            return Err(ValidationError::NodeSemanticViolation {
                                func: f.name.clone(),
                                node_index: i,
                                reason: "map requires an array".to_owned(),
                            });
                        };
                        vec![ty.element_type.as_ref()]
                    }
                    NodePayload::Invoke { operands, .. } => {
                        operands.iter().map(|r| f.get_node_ty(*r)).collect()
                    }
                    _ => unreachable!("matched call operation"),
                };
                let op = node.payload.get_operator();
                if argument_types.len() != callee.params.len() {
                    return Err(ValidationError::NodeSemanticViolation {
                        func: f.name.clone(),
                        node_index: i,
                        reason: format!(
                            "{op} of '{}' expects {} operands, got {}",
                            to_apply,
                            callee.params.len(),
                            argument_types.len()
                        ),
                    });
                }
                for (ty, parameter) in argument_types.into_iter().zip(callee.param_nodes()) {
                    if *ty != parameter.ty {
                        return Err(ValidationError::NodeSemanticViolation {
                            func: f.name.clone(),
                            node_index: i,
                            reason: format!(
                                "{op} operand for parameter '{}' must have type {}, got {}",
                                parameter.param_name(),
                                parameter.ty,
                                ty
                            ),
                        });
                    }
                }
            }
            NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } => {
                let Some(lookup) = lookup else {
                    return Err(ValidationError::RequiresPackageContext {
                        func: f.name.clone(),
                        node_index: i,
                        op: node.payload.get_operator().to_string(),
                    });
                };
                let Some(body_fn) = lookup.get(body) else {
                    return Err(ValidationError::UnknownCallee {
                        func: f.name.clone(),
                        callee: body.clone(),
                    });
                };
                if matches!(lookup, CalleeLookup::Unverified(_))
                    && checked_callees.insert(body_fn.name.as_str())
                {
                    validate_fn_signature(body_fn)?;
                }
                let expected_param_count = 2 + invariant_args.len();
                if body_fn.params.len() != expected_param_count {
                    return Err(ValidationError::NodeSemanticViolation {
                        func: f.name.clone(),
                        node_index: i,
                        reason: format!(
                            "counted_for body '{}' expects {} parameters, got {}",
                            body,
                            expected_param_count,
                            body_fn.params.len()
                        ),
                    });
                }
                let max_i = stride
                    .checked_mul(trip_count.saturating_sub(1))
                    .ok_or_else(|| ValidationError::NodeSemanticViolation {
                        func: f.name.clone(),
                        node_index: i,
                        reason: "counted_for induction range overflows usize".to_string(),
                    })?;
                let minimum_i_width = if *trip_count <= 1 {
                    1
                } else if max_i == 0 {
                    0
                } else {
                    (usize::BITS - max_i.leading_zeros()) as usize
                };
                match &body_fn.get_param(0).ty {
                    Type::Bits(width) if *width >= minimum_i_width => {}
                    actual => {
                        return Err(ValidationError::NodeSemanticViolation {
                            func: f.name.clone(),
                            node_index: i,
                            reason: format!(
                                "counted_for body induction parameter must be bits[N] with N >= {}, got {}",
                                minimum_i_width, actual
                            ),
                        });
                    }
                }
                let init_ty = &f.get_node(*init).ty;
                if body_fn.get_param(1).ty != *init_ty || body_fn.ret_ty != *init_ty {
                    return Err(ValidationError::NodeSemanticViolation {
                        func: f.name.clone(),
                        node_index: i,
                        reason: format!(
                            "counted_for body '{}' carry parameter and result must have type {}",
                            body, init_ty
                        ),
                    });
                }
                for (argument, parameter) in
                    invariant_args.iter().zip(body_fn.param_nodes().skip(2))
                {
                    if f.get_node(*argument).ty != parameter.ty {
                        return Err(ValidationError::NodeSemanticViolation {
                            func: f.name.clone(),
                            node_index: i,
                            reason: format!(
                                "counted_for invariant parameter '{}' must have type {}, got {}",
                                parameter.param_name(),
                                parameter.ty,
                                f.get_node(*argument).ty
                            ),
                        });
                    }
                }
            }
            _ => {}
        }

        // Validate register usage (block-only).
        match &node.payload {
            NodePayload::RegisterRead { register } => {
                if !allow_registers {
                    return Err(ValidationError::RegisterOpInFunction {
                        func: f.name.clone(),
                        node_index: i,
                    });
                }
                if register_type_resolver(register).is_none() {
                    return Err(ValidationError::UnknownRegister {
                        func: f.name.clone(),
                        node_index: i,
                        register: register.clone(),
                    });
                }
            }
            NodePayload::RegisterWrite {
                register,
                arg,
                load_enable,
                reset,
            } => {
                if !allow_registers {
                    return Err(ValidationError::RegisterOpInFunction {
                        func: f.name.clone(),
                        node_index: i,
                    });
                }
                let reg_ty = register_type_resolver(register).ok_or_else(|| {
                    ValidationError::UnknownRegister {
                        func: f.name.clone(),
                        node_index: i,
                        register: register.clone(),
                    }
                })?;
                let arg_ty = f.get_node(*arg).ty.clone();
                if reg_ty != arg_ty {
                    return Err(ValidationError::RegisterWriteTypeMismatch {
                        func: f.name.clone(),
                        node_index: i,
                        register: register.clone(),
                        expected: reg_ty,
                        actual: arg_ty,
                    });
                }
                if let Some(le) = load_enable {
                    let le_ty = f.get_node(*le).ty.clone();
                    if le_ty != Type::Bits(1) {
                        return Err(ValidationError::RegisterWriteLoadEnableTypeMismatch {
                            func: f.name.clone(),
                            node_index: i,
                            actual: le_ty,
                        });
                    }
                }
                if let Some(rst) = reset {
                    let rst_ty = f.get_node(*rst).ty.clone();
                    if rst_ty != Type::Bits(1) {
                        return Err(ValidationError::RegisterWriteResetTypeMismatch {
                            func: f.name.clone(),
                            node_index: i,
                            actual: rst_ty,
                        });
                    }
                }
            }
            NodePayload::InstantiationInput {
                instantiation,
                port_name,
                arg,
            } => {
                let Some(info_map) = instantiation_info else {
                    return Err(ValidationError::InstantiationOpInFunction {
                        func: f.name.clone(),
                        node_index: i,
                    });
                };
                let inst_info = info_map.get(instantiation).ok_or_else(|| {
                    ValidationError::UnknownInstantiation {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                    }
                })?;
                let expected_ty = inst_info.input_types.get(port_name).ok_or_else(|| {
                    ValidationError::UnknownInstantiationPort {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Input,
                    }
                })?;
                let arg_ty = f.get_node(*arg).ty.clone();
                if &arg_ty != expected_ty {
                    return Err(ValidationError::InstantiationPortTypeMismatch {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Input,
                        expected: expected_ty.clone(),
                        actual: arg_ty,
                    });
                }
                let used_ports = used_instantiation_inputs
                    .get_mut(instantiation)
                    .expect("instantiation input map must exist");
                if !used_ports.insert(port_name.clone()) {
                    return Err(ValidationError::DuplicateInstantiationPort {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Input,
                    });
                }
            }
            NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } => {
                let Some(info_map) = instantiation_info else {
                    return Err(ValidationError::InstantiationOpInFunction {
                        func: f.name.clone(),
                        node_index: i,
                    });
                };
                let inst_info = info_map.get(instantiation).ok_or_else(|| {
                    ValidationError::UnknownInstantiation {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                    }
                })?;
                let expected_ty = inst_info.output_types.get(port_name).ok_or_else(|| {
                    ValidationError::UnknownInstantiationPort {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Output,
                    }
                })?;
                if &node.ty != expected_ty {
                    return Err(ValidationError::InstantiationPortTypeMismatch {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Output,
                        expected: expected_ty.clone(),
                        actual: node.ty.clone(),
                    });
                }
                let used_ports = used_instantiation_outputs
                    .get_mut(instantiation)
                    .expect("instantiation output map must exist");
                if !used_ports.insert(port_name.clone()) {
                    return Err(ValidationError::DuplicateInstantiationPort {
                        func: f.name.clone(),
                        node_index: i,
                        instantiation: instantiation.clone(),
                        port_name: port_name.clone(),
                        direction: InstantiationPortDirection::Output,
                    });
                }
            }
            _ => {}
        }

        // Enforce that bitwise n-ary ops have identically typed bit operands.
        if let NodePayload::Nary(op, elems) = &node.payload {
            match op {
                NaryOp::And | NaryOp::Or | NaryOp::Xor | NaryOp::Nand | NaryOp::Nor => {
                    if elems.is_empty() {
                        return Err(ValidationError::NodeSemanticViolation {
                            func: f.name.clone(),
                            node_index: i,
                            reason: format!(
                                "{} requires at least one operand",
                                node.payload.get_operator()
                            ),
                        });
                    }
                    let first_ty = f.get_node(elems[0]).ty.clone();
                    log::trace!(
                        "validating nary op: {:?} first_ty: {:?}",
                        node.payload,
                        first_ty
                    );
                    // Require bits type and identical types across all
                    // operands.
                    for nr in elems.iter().skip(1) {
                        let operand_ty = &f.get_node(*nr).ty;
                        log::trace!(
                            "=> validating nary op: {:?} operand_ty: {:?}",
                            node.payload,
                            operand_ty
                        );
                        if operand_ty != &first_ty {
                            return Err(ValidationError::NaryBitwiseOperandTypeMismatch {
                                func: f.name.clone(),
                                node_index: i,
                            });
                        }
                    }
                }
                NaryOp::Concat => {
                    // Does not require identical types across all operands.
                }
            }
        }

        if let NodePayload::ExtNaryAdd { terms, arch: _ } = &node.payload {
            if !matches!(node.ty, Type::Bits(_)) {
                return Err(ValidationError::ExtNaryAddResultTypeMismatch {
                    func: f.name.clone(),
                    node_index: i,
                    actual: node.ty.clone(),
                });
            }
            for term in terms.iter() {
                if !matches!(f.get_node(term.operand).ty, Type::Bits(_)) {
                    return Err(ValidationError::ExtNaryAddOperandTypeMismatch {
                        func: f.name.clone(),
                        node_index: i,
                    });
                }
            }
        }

        if let NodePayload::ExtMaskLow { count } = &node.payload {
            if !matches!(node.ty, Type::Bits(_)) {
                return Err(ValidationError::ExtMaskLowResultTypeMismatch {
                    func: f.name.clone(),
                    node_index: i,
                    actual: node.ty.clone(),
                });
            }
            if !matches!(f.get_node(*count).ty, Type::Bits(_)) {
                return Err(ValidationError::ExtMaskLowCountTypeMismatch {
                    func: f.name.clone(),
                    node_index: i,
                });
            }
        }

        if matches!(
            node.payload,
            NodePayload::Binop(Binop::Smulp | Binop::Umulp, _, _)
        ) {
            let valid_result_type = matches!(
                &node.ty,
                Type::Tuple(members)
                    if members.len() == 2
                        && members[0] == members[1]
                        && matches!(members[0].as_ref(), Type::Bits(_))
            );
            if !valid_result_type {
                return Err(ValidationError::PartialProductResultTypeMismatch {
                    func: f.name.clone(),
                    node_index: i,
                    actual: node.ty.clone(),
                });
            }
        }

        crate::ir_verify::verify_node_xls_semantics(f, i).map_err(|reason| {
            ValidationError::NodeSemanticViolation {
                func: f.name.clone(),
                node_index: i,
                reason,
            }
        })?;

        // After structural checks, ensure deduced node type matches declared.
        match deduce_graph_result_type(
            f,
            &node.payload,
            |callee| {
                lookup
                    .and_then(|lookup| lookup.get(callee))
                    .map(|f| f.ret_ty.clone())
            },
            |register| register_type_resolver(register),
        ) {
            Ok(Some(deduced)) => {
                if deduced != node.ty {
                    return Err(ValidationError::NodeTypeMismatch {
                        func: f.name.clone(),
                        node_index: i,
                        deduced,
                        actual: node.ty.clone(),
                    });
                }
            }
            Ok(None) => {
                // No deduction available for this payload; skip.
            }
            Err(e) => {
                return Err(ValidationError::TypeDeductionFailure {
                    func: f.name.clone(),
                    node_index: i,
                    reason: e.to_string(),
                });
            }
        }
    }

    if let Some(info_map) = instantiation_info {
        for (inst_name, inst_info) in info_map.iter() {
            if !inst_info.require_complete_mapping {
                continue;
            }
            let used_inputs = used_instantiation_inputs
                .get(inst_name)
                .cloned()
                .unwrap_or_default();
            let missing_inputs: Vec<String> = inst_info
                .input_types
                .keys()
                .filter(|k| !used_inputs.contains(*k))
                .cloned()
                .collect();
            if !missing_inputs.is_empty() {
                return Err(ValidationError::MissingInstantiationPorts {
                    func: f.name.clone(),
                    instantiation: inst_name.clone(),
                    missing: missing_inputs,
                    direction: InstantiationPortDirection::Input,
                });
            }
            let used_outputs = used_instantiation_outputs
                .get(inst_name)
                .cloned()
                .unwrap_or_default();
            let missing_outputs: Vec<String> = inst_info
                .output_types
                .keys()
                .filter(|k| !used_outputs.contains(*k))
                .cloned()
                .collect();
            if !missing_outputs.is_empty() {
                return Err(ValidationError::MissingInstantiationPorts {
                    func: f.name.clone(),
                    instantiation: inst_name.clone(),
                    missing: missing_outputs,
                    direction: InstantiationPortDirection::Output,
                });
            }
        }
    }
    Ok(())
}

fn collect_prior_blocks<'a>(
    p: &'a Package,
    member_index: usize,
) -> std::collections::HashMap<String, &'a Block> {
    let mut prior = std::collections::HashMap::new();
    for member in p.members.iter().take(member_index) {
        if let PackageMember::Block(block) = member {
            prior.insert(block.name.clone(), block);
        }
    }
    prior
}

fn build_instantiation_info<'p>(
    block: &Block,
    get_block: &dyn std::ops::Fn(&str) -> Option<&'p Block>,
    lookup: CalleeLookup<'_, '_>,
) -> Result<BTreeMap<String, InstantiationInfo>, ValidationError> {
    let mut info_map = BTreeMap::new();
    for inst in &block.instantiations {
        if let InstantiationKind::OpaqueExternBlock { ports, .. } = &inst.kind {
            let mut input_types = BTreeMap::new();
            let mut output_types = BTreeMap::new();
            for port in ports {
                match &port.kind {
                    OpaqueExternPortKind::Input(ty) => {
                        input_types.insert(port.name.clone(), ty.clone());
                    }
                    OpaqueExternPortKind::Output(ty) => {
                        output_types.insert(port.name.clone(), ty.clone());
                    }
                    OpaqueExternPortKind::Clock | OpaqueExternPortKind::Inout(_) => {
                        // Those pins are connected through separate mechanisms.
                    }
                }
            }
            validate_extern_input_casts(block, inst, &input_types)?;
            info_map.insert(
                inst.name.clone(),
                InstantiationInfo {
                    input_types,
                    output_types,
                    require_complete_mapping: true,
                },
            );
            continue;
        }
        if inst.kind == InstantiationKind::Extern {
            let foreign_function = lookup
                .get(&inst.block)
                .expect("foreign function missing after target validation");
            if matches!(lookup, CalleeLookup::Unverified(_)) {
                validate_fn_signature(foreign_function)?;
            }
            let mut input_types = BTreeMap::new();
            for param in foreign_function.param_nodes() {
                collect_external_port_types(param.param_name(), &param.ty, &mut input_types);
            }
            let mut output_types = BTreeMap::new();
            collect_external_port_types("return", &foreign_function.ret_ty, &mut output_types);
            info_map.insert(
                inst.name.clone(),
                InstantiationInfo {
                    input_types,
                    output_types,
                    require_complete_mapping: false,
                },
            );
            continue;
        }
        let callee =
            get_block(&inst.block).ok_or_else(|| ValidationError::InstantiationBlockNotFound {
                func: block.name.clone(),
                instantiation: inst.name.clone(),
                block: inst.block.clone(),
            })?;
        let input_types = callee
            .input_ports()
            .map(|port| {
                (
                    callee.port_name(port).to_string(),
                    callee.port_type(port).clone(),
                )
            })
            .collect();
        validate_extern_input_casts(block, inst, &input_types)?;
        let output_types = callee
            .output_ports()
            .map(|port| {
                (
                    callee.port_name(port).to_string(),
                    callee.port_type(port).clone(),
                )
            })
            .collect();
        info_map.insert(
            inst.name.clone(),
            InstantiationInfo {
                input_types,
                output_types,
                require_complete_mapping: true,
            },
        );
    }
    Ok(info_map)
}

/// Checks that SystemVerilog casts name valid data inputs in the local
/// signature.
fn validate_extern_input_casts(
    block: &Block,
    inst: &ir::Instantiation,
    input_types: &BTreeMap<String, Type>,
) -> Result<(), ValidationError> {
    let input_casts = match &inst.kind {
        InstantiationKind::BehavioralExternBlock { input_casts, .. }
        | InstantiationKind::OpaqueExternBlock { input_casts, .. } => input_casts,
        InstantiationKind::Block | InstantiationKind::Extern => return Ok(()),
    };
    let violation = |reason| ValidationError::BlockInvariantViolation {
        block: block.name.clone(),
        reason,
    };
    for (port_name, sv_type) in input_casts {
        let input_type = input_types.get(port_name).ok_or_else(|| {
            violation(format!(
                "extern block instance '{}' has no data input '{port_name}' for input_casts",
                inst.name
            ))
        })?;
        ir::validate_extern_block_input_cast(&inst.name, port_name, input_type, sv_type)
            .map_err(violation)?;
    }
    Ok(())
}

/// Records aggregate external ports and each addressable tuple component.
fn collect_external_port_types(name: &str, ty: &Type, port_types: &mut BTreeMap<String, Type>) {
    port_types.insert(name.to_string(), ty.clone());
    if let Type::Tuple(elements) = ty {
        for (index, element) in elements.iter().enumerate() {
            collect_external_port_types(&format!("{}.{}", name, index), element, port_types);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;
    use crate::ir_parser::Parser;

    #[test]
    fn inout_net_permitted_connections() {
        let read = "sample: bits[1] = ext_inout_read(net=bus, id=3)";
        let drive = "drive: () = ext_inout_drive(one, one, net=bus, id=3)";
        let child = r#"instantiation u(block=device, kind=block)
  link: () = ext_instantiation_inout(instantiation=u, port_name=io, net=bus, id=3)"#;
        let no_ports: &[&str] = &[];
        let single_port: &[&str] = &["pad"];
        for (ports, connection, error) in [
            (no_ports, "", Some("inout net 'bus' has no connections")),
            (single_port, "", None),
            (&["a", "b"][..], "", None),
            (no_ports, read, None),
            (no_ports, drive, None),
            (no_ports, child, None),
            (single_port, read, None),
            (single_port, drive, None),
            (single_port, child, None),
        ] {
            let header = ports
                .iter()
                .map(|p| format!("{p}: bits[1]"))
                .collect::<Vec<_>>()
                .join(", ");
            let public = ports
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    format!(
                        "{name}: () = ext_inout_port(name={name}, net=bus, id={})",
                        index + 6
                    )
                })
                .collect::<Vec<_>>()
                .join("\n  ");
            let source = format!(
                r#"package connections
block device(io: bits[1]) {{
  ext_inout_net pin(bits[1])
  io: () = ext_inout_port(name=io, net=pin, id=5)
  sense: bits[1] = ext_inout_read(net=pin, id=1)
}}
top block test({header}) {{
  ext_inout_net bus(bits[1])
  ext_inout_net observed(bits[1])
  {public}
  one: bits[1] = literal(value=1, id=2)
  {connection}
  other_read: bits[1] = ext_inout_read(net=observed, id=4)
}}"#
            );
            let package = Parser::new(&source).parse_package().unwrap();
            assert_eq!(
                validate_package(&package),
                error.map_or(Ok(()), |reason| Err(
                    ValidationError::BlockInvariantViolation {
                        block: "test".into(),
                        reason: reason.into(),
                    }
                )),
                "{source}"
            );
        }
    }

    #[test]
    fn child_net_with_only_a_public_port_can_bind_to_a_parent_net() {
        let source = r#"package bound_child
block child(pad: bits[1]) {
  ext_inout_net pin(bits[1])
  pad: () = ext_inout_port(name=pad, net=pin, id=2)
}
top block parent(io: bits[1]) {
  ext_inout_net bus(bits[1])
  io: () = ext_inout_port(name=io, net=bus, id=3)
  instantiation u(block=child, kind=block)
  link: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=1)
}"#;
        for kind in [
            "kind=block",
            "module_name=external_cell, kind=behavioral_extern_block",
        ] {
            let source = source.replace("kind=block", kind);
            let package = Parser::new(&source).parse_package().unwrap();
            assert_eq!(validate_package(&package), Ok(()));

            let wrong_width = source
                .replace("parent(io: bits[1])", "parent(io: bits[2])")
                .replace("ext_inout_net bus(bits[1])", "ext_inout_net bus(bits[2])");
            let package = Parser::new(&wrong_width).parse_package().unwrap();
            assert_eq!(
                validate_package(&package),
                Err(ValidationError::BlockInvariantViolation {
                    block: "parent".to_string(),
                    reason: "ext_instantiation_inout node 1 references net 'bus' of type bits[2], got bits[1]"
                        .to_string(),
                }),
            );
        }
    }

    // Verifies: PIR and XLS use each block's last provenance name and kind.
    // Catches: Comparing raw spelling or counting an overridden origin.
    #[test]
    fn blocks_require_distinct_effective_provenance() {
        let function_f = r#"#![provenance(name="f", kind="function")]"#;
        let function_g = r#"#![provenance(name="g", kind="function")]"#;
        let proc_f = r#"#![provenance(name="f", kind="proc")]"#;
        let escaped_f = r#"#![provenance(kind="function", name="\x66")]"#;
        for (first, second, valid) in [
            ("", "", true),
            (function_f, function_g, true),
            (function_f, proc_f, true),
            (function_f, escaped_f, false),
            // When an attribute is repeated within a block, XLS uses the last.
            (function_f, &format!("{function_f}\n{function_g}"), true),
            (function_f, &format!("{function_g}\n{function_f}"), false),
        ] {
            let text =
                format!("package p\ntop block a() {{\n{first}\n}}\nblock b() {{\n{second}\n}}");
            let native = xlsynth::IrPackage::parse_ir(&text, None);
            assert_eq!(native.is_ok(), valid, "native: {text}");
            let package = Parser::new(&text).parse_package().unwrap();
            let result = validate_package(&package);
            let expected = if valid {
                Ok(())
            } else {
                Err(ValidationError::DuplicateBlockProvenance(BlockProvenance {
                    name: "f".into(),
                    kind: BlockProvenanceKind::Function,
                }))
            };
            assert_eq!(result, expected, "{text}");
        }
    }

    const VALID_REGISTER_BLOCK: &str = r#"package public_register_validation

top block register_block(clk: clock, rst: bits[1], enable: bits[1], data: bits[8], result: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state(bits[8], reset_value=7)
  rst: bits[1] = input_port(name=rst, id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  data: bits[8] = input_port(name=data, id=3)
  current: bits[8] = register_read(register=state, id=4)
  written: () = register_write(data, register=state, load_enable=enable, reset=rst, id=5)
  result: () = output_port(current, name=result, id=6)
}
"#;

    #[test]
    fn valid_resettable_register_passes_structural_validation() {
        let package = Parser::new(VALID_REGISTER_BLOCK).parse_package().unwrap();
        assert_eq!(validate_package(&package), Ok(()));
    }

    /// Mutates an otherwise valid block without letting the parser preempt
    /// checks.
    fn verify_mutated_register_block(
        mutate: impl FnOnce(&mut Block),
    ) -> Result<(), ValidationError> {
        let mut package = Parser::new(VALID_REGISTER_BLOCK).parse_package().unwrap();
        let PackageMember::Block(block) = &mut package.members[0] else {
            unreachable!()
        };
        mutate(block);
        validate_package(&package)
    }

    #[test]
    fn block_declarations_require_unique_resources_clock_writes_and_typed_resets() {
        let check = |result, reason: &str| {
            assert_eq!(
                result,
                Err(ValidationError::BlockInvariantViolation {
                    block: "register_block".to_string(),
                    reason: reason.to_string(),
                })
            )
        };
        check(
            verify_mutated_register_block(|block| {
                block
                    .ports
                    .retain(|port| !matches!(port, BlockPort::Clock(_)));
            }),
            "registers require a clock port",
        );
        check(
            verify_mutated_register_block(|block| {
                block.registers.push(block.registers[0].clone());
            }),
            "duplicate register 'state'",
        );
        check(
            verify_mutated_register_block(|block| {
                block.registers[0].reset_value = Some(crate::IrValue::make_ubits(7, 0).unwrap());
            }),
            "reset value for register 'state' has type bits[7], expected bits[8]",
        );
        check(
            verify_mutated_register_block(|block| {
                let node = block
                    .nodes
                    .iter_mut()
                    .find(|node| matches!(node.payload, NodePayload::RegisterWrite { .. }))
                    .unwrap();
                node.payload = NodePayload::Tuple(Vec::new());
            }),
            "register 'state' has no write",
        );
        check(
            verify_mutated_register_block(|block| {
                let instance = crate::ir::Instantiation {
                    name: "child".to_string(),
                    source_name: None,
                    source_replica_index: None,
                    block: "target".to_string(),
                    kind: InstantiationKind::Block,
                };
                block.instantiations = vec![instance.clone(), instance];
            }),
            "duplicate instantiation 'child'",
        );
        check(
            verify_mutated_register_block(|block| {
                block.instantiations.push(ir::Instantiation {
                    name: "child".to_string(),
                    source_name: None,
                    source_replica_index: None,
                    block: "target".to_string(),
                    kind: InstantiationKind::BehavioralExternBlock {
                        module_name: "invalid.module".to_string(),
                        parameters: BTreeMap::new(),
                        input_casts: BTreeMap::new(),
                    },
                });
            }),
            "extern block instance 'child' has an invalid module name 'invalid.module'",
        );
    }

    #[test]
    fn invalid_port_lists_and_duplicate_output_ids_are_rejected() {
        let check = |result: Result<(), ValidationError>, expected: &str| {
            let Err(ValidationError::NodeSemanticViolation { reason, .. }) = result else {
                panic!("expected a port invariant failure: {result:?}")
            };
            assert_eq!(reason, expected);
        };
        check(
            verify_mutated_register_block(|block| {
                let port = block.input_ports().next().unwrap();
                block.ports.push(BlockPort::Input(port));
            }),
            "block port is listed more than once",
        );
        check(
            verify_mutated_register_block(|block| {
                block
                    .ports
                    .retain(|port| !matches!(port, BlockPort::Output(_)));
            }),
            "port node is missing from the block interface",
        );
        check(
            verify_mutated_register_block(|block| {
                block
                    .ports
                    .push(BlockPort::Output(NodeRef { index: usize::MAX }));
            }),
            "block port references a missing node",
        );
        check(
            verify_mutated_register_block(|block| {
                let output = block.output_ports().next().unwrap();
                for port in &mut block.ports {
                    if *port == BlockPort::Output(output) {
                        *port = BlockPort::Input(output);
                    }
                }
            }),
            "block port direction does not match its node",
        );
        assert_eq!(
            verify_mutated_register_block(|block| {
                let output = block.output_ports().next().unwrap();
                let input = block.input_ports().next().unwrap();
                block.get_node_mut(output).text_id = block.get_node(input).text_id;
            }),
            Err(ValidationError::DuplicateTextId {
                func: "register_block".to_string(),
                text_id: 1
            })
        );
    }

    #[test]
    fn duplicate_register_reads_are_rejected() {
        let duplicated = VALID_REGISTER_BLOCK.replace(
            "  result: () = output_port",
            "  duplicate: bits[8] = register_read(register=state, id=7)\n  result: () = output_port",
        );
        let package = Parser::new(&duplicated).parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::RegisterReadCountMismatch {
                block: "register_block".to_owned(),
                register: "state".to_owned(),
                actual: 2,
            })
        );
    }

    #[test]
    fn missing_register_reads_are_rejected() {
        let missing = VALID_REGISTER_BLOCK
            .replace(
                r#"  current: bits[8] = register_read(register=state, id=4)
"#,
                "",
            )
            .replace("output_port(current", "output_port(data");
        let package = Parser::new(&missing).parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::RegisterReadCountMismatch {
                block: "register_block".to_owned(),
                register: "state".to_owned(),
                actual: 0,
            })
        );
    }

    #[test]
    fn resettable_register_write_requires_a_reset_operand() {
        let ir = VALID_REGISTER_BLOCK.replace(", reset=rst, id=5", ", id=5");
        let package = Parser::new(&ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::RegisterWriteResetPresenceMismatch {
                register_has_reset_value: true,
                write_has_reset: false,
                ..
            })
        ));
    }

    #[test]
    fn register_write_reset_requires_a_declared_reset_value() {
        let ir = VALID_REGISTER_BLOCK.replace("state(bits[8], reset_value=7)", "state(bits[8])");
        let package = Parser::new(&ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::RegisterWriteResetPresenceMismatch {
                register_has_reset_value: false,
                write_has_reset: true,
                ..
            })
        ));
    }

    #[test]
    fn resettable_register_requires_a_declared_block_reset_port() {
        let ir = VALID_REGISTER_BLOCK.replace(
            "  #![reset(port=\"rst\", asynchronous=false, active_low=false)]\n",
            "",
        );
        let package = Parser::new(&ir).parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::BlockInvariantViolation {
                block: "register_block".to_string(),
                reason: "register 'state' has a reset value but the block has no reset port"
                    .to_string(),
            })
        );
    }

    #[test]
    fn block_reset_metadata_requires_a_single_bit_input() {
        let mut package = Parser::new(VALID_REGISTER_BLOCK).parse_package().unwrap();
        let PackageMember::Block(block) = &mut package.members[0] else {
            unreachable!()
        };
        block.reset.as_mut().unwrap().port = block.get_input_port("data").unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::InvalidBlockResetPort {
                block: "register_block".to_owned(),
                port: "data".to_owned(),
            })
        );
    }

    #[test]
    fn multiple_enabled_writes_to_one_register_are_valid() {
        let ir = VALID_REGISTER_BLOCK.replace(
            "  result: () = output_port",
            "  disabled: bits[1] = not(enable, id=7)\n  second_write: () = register_write(data, register=state, load_enable=disabled, reset=rst, id=8)\n  result: () = output_port",
        );
        let package = Parser::new(&ir).parse_package().unwrap();
        assert_eq!(validate_package(&package), Ok(()));
    }

    #[test]
    fn multiple_register_writes_all_require_load_enables() {
        let ir = VALID_REGISTER_BLOCK.replace(
            "  result: () = output_port",
            "  second_write: () = register_write(data, register=state, reset=rst, id=7)\n  result: () = output_port",
        );
        let package = Parser::new(&ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::MultipleRegisterWritesRequireLoadEnable { register, .. })
                if register == "state"
        ));
    }

    #[test]
    fn multiple_register_writes_must_share_the_same_reset_operand() {
        let ir = VALID_REGISTER_BLOCK
            .replace("rst: bits[1], enable:", "rst: bits[1], other_reset: bits[1], enable:")
            .replace(
                "  enable: bits[1] = input_port",
                "  other_reset: bits[1] = input_port(name=other_reset, id=7)\n  enable: bits[1] = input_port",
            )
            .replace(
                "  result: () = output_port",
                "  second_write: () = register_write(data, register=state, load_enable=enable, reset=other_reset, id=8)\n  result: () = output_port",
            );
        let package = Parser::new(&ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::MultipleRegisterWritesResetMismatch { register, .. })
                if register == "state"
        ));
    }

    #[test]
    fn validate_package_ok() {
        let ir = r#"
        package test

        fn foo(x: bits[1]) -> bits[1] {
          ret add.2: bits[1] = add(x, x)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        validate_package(&pkg).unwrap();
    }

    #[test]
    fn partial_product_accepts_explicit_result_width_independent_of_operands() {
        let ir = r#"
        package test

        fn foo(x: bits[6]) -> (bits[29], bits[29]) {
          ret split: (bits[29], bits[29]) = umulp(x, x, id=2)
        }
        "#;
        let pkg = Parser::new(ir).parse_package().unwrap();
        validate_package(&pkg).unwrap();
    }

    #[test]
    fn partial_product_rejects_non_pair_result_type() {
        let ir = r#"
        package test

        fn foo(x: bits[6]) -> bits[29] {
          ret split: bits[29] = umulp(x, x, id=2)
        }
        "#;
        let pkg = Parser::new(ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&pkg),
            Err(ValidationError::PartialProductResultTypeMismatch { .. })
        ));
    }

    #[test]
    fn static_bit_slice_rejects_range_beyond_operand_width() {
        let ir = r#"
        package test

        fn foo(x: bits[8] id=1) -> bits[2] {
          ret slice: bits[2] = bit_slice(x, start=7, width=2, id=2)
        }
        "#;
        let pkg = Parser::new(ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&pkg),
            Err(ValidationError::BitSliceOutOfBounds {
                start: 7,
                width: 2,
                operand_width: 8,
                ..
            })
        ));
    }

    #[test]
    fn undefined_operand_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[1]) -> bits[1] {
          tmp: bits[1] = add(x, x, id=2)
          ret neg: bits[1] = neg(tmp, id=3)
        }
        "#;
        let mut parser = Parser::new(ir);
        let mut pkg = parser.parse_package().unwrap();
        {
            let f = pkg
                .members
                .iter_mut()
                .find_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    _ => None,
                })
                .unwrap();
            // Make node 1 reference a future node (index 2).
            if let NodePayload::Binop(_, ref mut a, _) = f.nodes[2].payload {
                *a = ir::NodeRef { index: 2 };
            }
        }
        let f = pkg
            .members
            .iter()
            .find_map(|m| match m {
                PackageMember::Function(f) => Some(f),
                _ => None,
            })
            .unwrap();
        assert!(matches!(
            validate_fn(f, &pkg),
            Err(ValidationError::OperandUsesUndefined { .. })
        ));
    }

    #[test]
    fn return_type_mismatch_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[1]) -> bits[1] {
          ret add.2: bits[1] = add(x, x)
        }
        "#;
        let mut parser = Parser::new(ir);
        let mut pkg = parser.parse_package().unwrap();
        {
            let f = pkg
                .members
                .iter_mut()
                .find_map(|m| match m {
                    PackageMember::Function(f) => Some(f),
                    _ => None,
                })
                .unwrap();
            f.ret_ty = Type::Bits(2);
        }
        let f = pkg
            .members
            .iter()
            .find_map(|m| match m {
                PackageMember::Function(f) => Some(f),
                _ => None,
            })
            .unwrap();
        assert!(matches!(
            validate_fn(f, &pkg),
            Err(ValidationError::ReturnTypeMismatch { .. })
        ));
    }

    #[test]
    fn duplicate_text_id_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[1]) -> bits[1] {
          a: bits[1] = add(x, x, id=2)
          b: bits[1] = add(a, x, id=2)
          ret b: bits[1] = identity(b, id=3)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        let f = pkg.get_top_fn().unwrap();
        assert!(matches!(
            validate_fn(f, &pkg),
            Err(ValidationError::DuplicateTextId { .. })
        ));
    }

    #[test]
    fn name_operator_prefix_mismatch_fails() {
        let ir = r#"
        package test

        fn foo() -> bits[8] {
          ret one.2: bits[8] = literal(value=1, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        let err = parser.parse_package().unwrap_err();
        assert_eq!(
            format!("{}", err),
            "ParseError: node name dotted prefix 'one' does not match operator 'literal'"
        );
    }

    #[test]
    fn manual_construct_one_dot_id_literal_fails() {
        // Build a function programmatically containing a node named "one.2"
        // with operator literal(id=2). This should fail with
        // NodeNameOpMismatch.
        let mut pkg = ir::Package {
            name: "test".to_string(),
            file_table: ir::FileTable::new(),
            members: Vec::new(),
            top: Some(("f".to_string(), ir::MemberType::Function)),
        };
        let lit_node = ir::Node {
            text_id: 2,
            name: Some("one.2".to_string()),
            ty: ir::Type::Bits(8),
            payload: ir::NodePayload::Literal(crate::IrValue::make_ubits(8, 1).unwrap()),
            pos: None,
        };
        let f = ir::Fn {
            graph: ir::NodeGraph {
                name: "f".to_string(),
                nodes: vec![
                    ir::Node {
                        text_id: 0,
                        name: Some("reserved_zero_node".to_string()),
                        ty: ir::Type::nil(),
                        payload: ir::NodePayload::Nil,
                        pos: None,
                    },
                    lit_node,
                ],
                outer_attrs: Vec::new(),
                inner_attrs: Vec::new(),
            },
            params: Vec::new(),
            ret_ty: ir::Type::Bits(8),
            ret_node_ref: Some(ir::NodeRef { index: 1 }),
        };
        pkg.members.push(ir::PackageMember::Function(f.clone()));
        let fref = pkg.get_top_fn().unwrap();
        assert!(matches!(
            super::validate_fn(fref, &pkg),
            Err(ValidationError::NodeNameOpMismatch { .. })
        ));
    }

    #[test]
    fn param_id_mismatch_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[1] id=7) -> bits[1] {
          x: bits[1] = param(name=x, id=1)
          ret x: bits[1] = identity(x, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        // Now rejected at parse-time due to name/id mismatch on param node.
        let err = parser.parse_package().unwrap_err();
        assert_eq!(
            format!("{}", err),
            "ParseError: param name/id mismatch: name=x id=1"
        );
    }

    #[test]
    fn unknown_callee_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[8]) -> bits[8] {
          ret r: bits[8] = invoke(x, to_apply=bar, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        let f = pkg.get_top_fn().unwrap();
        assert!(matches!(
            validate_fn(f, &pkg),
            Err(ValidationError::UnknownCallee { .. })
        ));
    }

    #[test]
    fn duplicate_param_node_id_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[8]) -> bits[8] {
          ret x: bits[8] = identity(x, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        let mut pkg = parser.parse_package().unwrap();
        {
            let f = pkg.get_top_fn_mut().unwrap();
            // Add another signature parameter sharing x's textual ID. Its
            // name and reference are distinct so the ID check is exercised.
            let text_id = f.get_param(0).text_id;
            let dup = ir::Node {
                text_id,
                name: Some("y".to_string()),
                ty: f.get_param(0).ty.clone(),
                payload: ir::NodePayload::Param,
                pos: None,
            };
            f.params.push(NodeRef {
                index: f.nodes.len(),
            });
            f.nodes.push(dup);
        }
        let f_ro = pkg.get_top_fn().unwrap();
        assert!(matches!(
            validate_fn(f_ro, &pkg),
            Err(ValidationError::DuplicateTextId { .. })
        ));
    }

    #[test]
    fn missing_param_node_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[8]) -> bits[8] {
          ret x: bits[8] = identity(x, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        let mut pkg = parser.parse_package().unwrap();
        {
            let f = pkg.get_top_fn_mut().unwrap();
            // Remove the Param node for 'x'. It should be at index 1.
            let idx = f
                .nodes
                .iter()
                .position(|n| matches!(n.payload, NodePayload::Param))
                .unwrap();
            f.nodes.remove(idx);
        }
        let f_ro = pkg.get_top_fn().unwrap();
        let err = validate_fn(f_ro, &pkg).unwrap_err();
        assert!(matches!(
            err,
            ValidationError::MissingParamNode { .. } | ValidationError::OperandUsesUndefined { .. }
        ));
    }

    #[test]
    fn duplicate_param_name_fails() {
        let ir = r#"
        package test

        fn foo(x: bits[8], x: bits[8]) -> bits[8] {
          ret x: bits[8] = identity(x, id=2)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        let f = pkg.get_top_fn().unwrap();
        assert!(matches!(
            validate_fn(f, &pkg),
            Err(ValidationError::DuplicateParamName { .. })
        ));
    }

    #[test]
    fn package_level_invoke_type_mismatch_fails() {
        let ir = r#"
        package test

        fn callee(x: bits[1] id=1) -> (bits[1], bits[1]) {
          ret tuple.3: (bits[1], bits[1]) = tuple(x, x, id=3)
        }

        fn foo(x: bits[1] id=1) -> bits[1] {
          invoke.2: bits[1] = invoke(x, to_apply=callee, id=2)
          ret identity.3: bits[1] = identity(invoke.2, id=3)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        // Public entry point should surface a node type mismatch error.
        let err = validate_package(&pkg).unwrap_err();
        match err {
            ValidationError::NodeTypeMismatch { .. } => {}
            other => panic!("expected NodeTypeMismatch, got {:?}", other),
        }
    }

    #[test]
    fn package_level_recursive_invoke_fails() {
        let ir = r#"
        package test

        fn first(x: bits[1] id=1) -> bits[1] {
          ret invoke.2: bits[1] = invoke(x, to_apply=second, id=2)
        }

        fn second(x: bits[1] id=3) -> bits[1] {
          ret invoke.4: bits[1] = invoke(x, to_apply=first, id=4)
        }
        "#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        assert!(matches!(
            validate_package(&pkg),
            Err(ValidationError::RecursiveFunctionReference { .. })
        ));
    }

    #[test]
    fn instantiation_requires_prior_block() {
        let ir = r#"
package inst_test

block my_block(in0: bits[32], in1: bits[32], out0: bits[32], out1: bits[32]) {
  instantiation inst_add(block=add_block, kind=block)
  in0: bits[32] = input_port(name=in0, id=1)
  in1: bits[32] = input_port(name=in1, id=2)
  instantiation_input.10: () = instantiation_input(in0, instantiation=inst_add, port_name=a, id=10)
  instantiation_input.11: () = instantiation_input(in1, instantiation=inst_add, port_name=b, id=11)
  instantiation_output.12: bits[32] = instantiation_output(instantiation=inst_add, port_name=x, id=12)
  instantiation_output.13: bits[32] = instantiation_output(instantiation=inst_add, port_name=y, id=13)
  out0: () = output_port(instantiation_output.12, name=out0, id=14)
  out1: () = output_port(instantiation_output.13, name=out1, id=15)
}

block add_block(a: bits[32], b: bits[32], x: bits[32], y: bits[32]) {
  a: bits[32] = input_port(name=a, id=3)
  b: bits[32] = input_port(name=b, id=4)
  x: () = output_port(a, name=x, id=5)
  y: () = output_port(b, name=y, id=6)
}
"#;
        for kind in [
            "kind=block",
            "module_name=external_adder, kind=behavioral_extern_block",
        ] {
            let ir = ir.replace("kind=block", kind);
            let pkg = Parser::new(&ir).parse_package().unwrap();
            assert_eq!(
                validate_package(&pkg),
                Err(ValidationError::InstantiationBlockNotFound {
                    func: "my_block".to_string(),
                    instantiation: "inst_add".to_string(),
                    block: "add_block".to_string(),
                })
            );
        }
    }

    #[test]
    fn external_instantiation_requires_existing_foreign_function() {
        let ir = r#"package external_test

top block wrapper(value: bits[8], result: bits[8]) {
  instantiation external_instance(foreign_function=missing, kind=extern)
  value: bits[8] = input_port(name=value, id=1)
  instantiation_input.2: () = instantiation_input(value, instantiation=external_instance, port_name=value, id=2)
  instantiation_output.3: bits[8] = instantiation_output(instantiation=external_instance, port_name=return, id=3)
  result: () = output_port(instantiation_output.3, name=result, id=4)
}
"#;
        let mut parser = Parser::new(ir);
        let package = parser.parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::InstantiationForeignFunctionNotFound {
                func: "wrapper".to_string(),
                instantiation: "external_instance".to_string(),
                foreign_function: "missing".to_string(),
            })
        );
    }

    const EXTERN_BLOCK_MODEL_BINDINGS: &str = r#"package extern_models

block model() {
}

block alternate() {
}

top block wrapper() {
  instantiation first(block=model, kind=behavioral_extern_block)
}

block later() {
  instantiation repeat(block=model, module_name=model, parameters={}, kind=behavioral_extern_block)
  instantiation alias(block=model, module_name=alternate, kind=behavioral_extern_block)
}
"#;

    #[test]
    fn extern_instances_require_one_behavioral_model_per_rtl_module() {
        let package = Parser::new(EXTERN_BLOCK_MODEL_BINDINGS)
            .parse_package()
            .unwrap();
        assert_eq!(validate_package(&package), Ok(()));

        let conflicting_ir = EXTERN_BLOCK_MODEL_BINDINGS.replace(
            "repeat(block=model, module_name=model",
            "repeat(block=alternate, module_name=model",
        );
        let package = Parser::new(&conflicting_ir).parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::ExternBlockModelConflict {
                module_name: "model".to_string(),
                parameters: BTreeMap::new(),
                first_model: "model".to_string(),
                first_instance: "wrapper.first".to_string(),
                model: "alternate".to_string(),
                instance: "later.repeat".to_string(),
            })
        );
    }

    #[test]
    fn extern_model_bindings_compare_decoded_parameter_maps() {
        let ir = r#"package specialized_models

block narrow() {
}

block wide() {
}

top block wrapper() {
  instantiation first(block=narrow, module_name=rtl, parameters={WIDTH:"42", BAR:"0"}, kind=behavioral_extern_block)
}

block later() {
  instantiation second(block=wide, module_name=rtl, parameters={BAR:"0", WIDTH:"43"}, kind=behavioral_extern_block)
}
"#;
        for width in ["43", " 42 ", "32'd42"] {
            let ir = ir.replace(r#"WIDTH:"43""#, &format!("WIDTH:\"{width}\""));
            let package = Parser::new(&ir).parse_package().unwrap();
            assert_eq!(validate_package(&package), Ok(()));
        }

        let conflicting_ir = ir.replace(r#"WIDTH:"43""#, r#"WIDTH:"\x34\x32""#);
        let package = Parser::new(&conflicting_ir).parse_package().unwrap();
        let error = validate_package(&package).unwrap_err();
        assert_eq!(
            error.to_string(),
            r#"external module 'rtl' with parameter overrides {BAR:"0", WIDTH:"42"} uses behavioral model 'narrow' in instance 'wrapper.first' and conflicting model 'wide' in instance 'later.second'"#
        );
        assert_eq!(
            error,
            ValidationError::ExternBlockModelConflict {
                module_name: "rtl".to_string(),
                parameters: BTreeMap::from([
                    ("BAR".to_string(), "0".to_string()),
                    ("WIDTH".to_string(), "42".to_string()),
                ]),
                first_model: "narrow".to_string(),
                first_instance: "wrapper.first".to_string(),
                model: "wide".to_string(),
                instance: "later.second".to_string(),
            }
        );
    }

    #[test]
    fn extern_block_instantiation_rejects_blank_parameter_expressions() {
        for instantiation in [
            r#"first(block=model, parameters={WIDTH:" \t"}, kind=behavioral_extern_block)"#,
            r#"first(module_name=rtl, ports={}, parameters={WIDTH:" \t"}, kind=opaque_extern_block)"#,
        ] {
            let ir = EXTERN_BLOCK_MODEL_BINDINGS.replace(
                "first(block=model, kind=behavioral_extern_block)",
                instantiation,
            );
            let package = Parser::new(&ir).parse_package().unwrap();
            assert_eq!(
                validate_package(&package),
                Err(ValidationError::BlockInvariantViolation {
                    block: "wrapper".to_string(),
                    reason: "extern block instance 'first' requires a nonempty SystemVerilog expression for parameter 'WIDTH'"
                        .to_string(),
                })
            );
        }
    }

    #[test]
    fn extern_model_bindings_check_replacement_against_later_blocks() {
        let package = Parser::new(EXTERN_BLOCK_MODEL_BINDINGS)
            .parse_and_verify_package()
            .unwrap();
        let replacement = Parser::new(
            "block wrapper() { instantiation first(block=alternate, module_name=model, kind=behavioral_extern_block) }",
        )
        .parse_block()
        .unwrap();
        assert_eq!(
            verify_block_structure_in_package(&replacement, &package, 2),
            Err(ValidationError::ExternBlockModelConflict {
                module_name: "model".to_string(),
                parameters: BTreeMap::new(),
                first_model: "alternate".to_string(),
                first_instance: "wrapper.first".to_string(),
                model: "model".to_string(),
                instance: "later.repeat".to_string(),
            })
        );
    }

    #[test]
    fn block_builder_rejects_conflicting_extern_models_before_appending() {
        let mut package = Parser::new(EXTERN_BLOCK_MODEL_BINDINGS)
            .parse_and_verify_package()
            .unwrap();
        let before = package.to_string();
        let mut builder = crate::BlockBuilder::new("new_user");
        builder
            .instantiate_extern_block(
                "new_instance",
                package.get_block("alternate").unwrap(),
                "model",
            )
            .unwrap();
        assert_eq!(
            builder.build_into_package(&mut package),
            Err(crate::BuilderError::InvalidOperation(
                "external module 'model' uses behavioral model 'model' in instance 'wrapper.first' \
                 and conflicting model 'alternate' in instance 'new_user.new_instance'"
                    .to_string(),
            ))
        );
        assert_eq!(package.to_string(), before);
    }

    #[test]
    fn opaque_extern_requires_typed_inline_port_bindings_and_a_parent_clock() {
        let ir = r#"package opaque

top block wrapper(clk: clock, din: bits[8], dout: bits[8], io: bits[1]) {
  ext_inout_net bus(bits[1])
  instantiation u(module_name=external_cell, ports={clk_i:clock, d:input bits[8], q:output bits[8], pad:inout bits[1]}, kind=opaque_extern_block)
  io: () = ext_inout_port(name=io, net=bus, id=1)
  din: bits[8] = input_port(name=din, id=2)
  send: () = instantiation_input(din, instantiation=u, port_name=d, id=3)
  receive: bits[8] = instantiation_output(instantiation=u, port_name=q, id=4)
  dout: () = output_port(receive, name=dout, id=5)
  link: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=6)
}
"#;
        let package = Parser::new(ir).parse_package().unwrap();
        assert_eq!(validate_package(&package), Ok(()));

        let wrong_port_type = ir.replace("q:output bits[8]", "q:output bits[16]");
        let package = Parser::new(&wrong_port_type).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::InstantiationPortTypeMismatch {
                direction: InstantiationPortDirection::Output,
                expected: Type::Bits(16),
                actual: Type::Bits(8),
                ..
            })
        ));

        let missing_input = ir.replace("d:input bits[8]", "d:input bits[8], reset:input bits[1]");
        let package = Parser::new(&missing_input).parse_package().unwrap();
        assert_eq!(
            validate_package(&package),
            Err(ValidationError::MissingInstantiationPorts {
                func: "wrapper".to_string(),
                instantiation: "u".to_string(),
                missing: vec!["reset".to_string()],
                direction: InstantiationPortDirection::Input,
            })
        );

        for (source, reason) in [
            (
                ir.replace("clk: clock, ", ""),
                "clocked opaque extern instance 'u' requires a clock on its parent block",
            ),
            (
                ir.replace("pad:inout bits[1]", "pad:inout bits[2]"),
                "ext_instantiation_inout node 6 references net 'bus' of type bits[1], got bits[2]",
            ),
            (
                ir.replace(
                    "  link: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=6)\n",
                    "",
                ),
                "missing inout binding u.pad",
            ),
        ] {
            let package = Parser::new(&source).parse_package().unwrap();
            assert_eq!(
                validate_package(&package),
                Err(ValidationError::BlockInvariantViolation {
                    block: "wrapper".to_string(),
                    reason: reason.to_string(),
                })
            );
        }
    }

    #[test]
    fn external_input_casts_require_data_inputs_and_named_sv_types() {
        let ir = r#"package enum_inputs

block model(clk_i: clock, mode: bits[2], active: bits[1]) {
  mode: bits[2] = input_port(name=mode, id=1)
  zero: bits[1] = literal(value=0, id=2)
  active: () = output_port(zero, name=active, id=3)
}

top block wrapper(clk: clock, mode: bits[2], active: bits[1]) {
  instantiation u(ATTRIBUTES)
  mode: bits[2] = input_port(name=mode, id=4)
  connected: () = instantiation_input(mode, instantiation=u, port_name=mode, id=5)
  received: bits[1] = instantiation_output(instantiation=u, port_name=active, id=6)
  active: () = output_port(received, name=active, id=7)
}
"#;
        for (target, kind) in [
            ("block=model, module_name=vendor", "behavioral_extern_block"),
            (
                "module_name=vendor, ports={clk_i:clock, mode:input bits[2], active:output bits[1]}",
                "opaque_extern_block",
            ),
        ] {
            let ir_with_cast = |port, sv_type| {
                let attributes =
                    format!(r#"{target}, input_casts={{{port}:"{sv_type}"}}, kind={kind}"#);
                ir.replace("ATTRIBUTES", &attributes)
            };
            let package_with_cast = |port, sv_type| {
                Parser::new(&ir_with_cast(port, sv_type))
                    .parse_package()
                    .unwrap()
            };
            let zero_width = ir_with_cast("mode", "pkg::mode_t").replace("bits[2]", "bits[0]");
            let zero_width = Parser::new(&zero_width).parse_package().unwrap();
            assert_eq!(
                validate_package(&zero_width),
                Err(ValidationError::BlockInvariantViolation {
                    block: "wrapper".to_string(),
                    reason: "extern block instance 'u' cannot cast zero-width input 'mode'"
                        .to_string(),
                })
            );
            for sv_type in ["mode$t", "pkg$rtl::mode$t"] {
                assert_eq!(
                    validate_package(&package_with_cast("mode", sv_type)),
                    Ok(())
                );
            }
            for port in ["clk_i", "active", "missing"] {
                assert_eq!(
                    validate_package(&package_with_cast(port, "pkg::mode_t")),
                    Err(ValidationError::BlockInvariantViolation {
                        block: "wrapper".to_string(),
                        reason: format!(
                            "extern block instance 'u' has no data input '{port}' for input_casts"
                        ),
                    })
                );
            }
            for sv_type in ["pkg::mode_t'(0)", "$pkg::mode_t", "pkg::$mode_t", "module"] {
                assert_eq!(
                    validate_package(&package_with_cast("mode", sv_type)),
                    Err(ValidationError::BlockInvariantViolation {
                        block: "wrapper".to_string(),
                        reason: format!(
                            "extern block instance 'u' input cast for port 'mode' requires a SystemVerilog type name, got '{sv_type}'"
                        ),
                    })
                );
            }
        }
    }

    #[test]
    fn extern_block_instantiation_checks_model_port_types() {
        let ir = r#"package external_test

block model(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block wrapper(input: bits[8], output: bits[16]) {
  instantiation u(block=model, module_name=external_cell, kind=behavioral_extern_block)
  input: bits[8] = input_port(name=input, id=3)
  connected: () = instantiation_input(input, instantiation=u, port_name=value, id=4)
  received: bits[16] = instantiation_output(instantiation=u, port_name=result, id=5)
  output: () = output_port(received, name=output, id=6)
}
"#;
        let package = Parser::new(ir).parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::InstantiationPortTypeMismatch {
                direction: InstantiationPortDirection::Output,
                expected: Type::Bits(8),
                actual: Type::Bits(16),
                ..
            })
        ));
    }

    #[test]
    fn external_instantiation_rejects_unknown_tuple_component() {
        let ir = r#"package external_test

fn external_pair(value: (bits[8], bits[16]) id=1) -> (bits[8], bits[16]) {
  ret value: (bits[8], bits[16]) = param(name=value, id=1)
}

top block wrapper(input: bits[8], result: bits[8]) {
  instantiation external_instance(foreign_function=external_pair, kind=extern)
  input: bits[8] = input_port(name=input, id=2)
  instantiation_input.3: () = instantiation_input(input, instantiation=external_instance, port_name=value.2, id=3)
  instantiation_output.4: bits[8] = instantiation_output(instantiation=external_instance, port_name=return.0, id=4)
  result: () = output_port(instantiation_output.4, name=result, id=5)
}
"#;
        let mut parser = Parser::new(ir);
        let package = parser.parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::UnknownInstantiationPort {
                direction: InstantiationPortDirection::Input,
                port_name,
                ..
            }) if port_name == "value.2"
        ));
    }

    #[test]
    fn external_instantiation_rejects_tuple_component_type_mismatch() {
        let ir = r#"package external_test

fn external_pair(value: (bits[8], bits[16]) id=1) -> (bits[8], bits[16]) {
  ret value: (bits[8], bits[16]) = param(name=value, id=1)
}

top block wrapper(input: bits[8], result: bits[8]) {
  instantiation external_instance(foreign_function=external_pair, kind=extern)
  input: bits[8] = input_port(name=input, id=2)
  instantiation_input.3: () = instantiation_input(input, instantiation=external_instance, port_name=value.1, id=3)
  instantiation_output.4: bits[8] = instantiation_output(instantiation=external_instance, port_name=return.0, id=4)
  result: () = output_port(instantiation_output.4, name=result, id=5)
}
"#;
        let mut parser = Parser::new(ir);
        let package = parser.parse_package().unwrap();
        assert!(matches!(
            validate_package(&package),
            Err(ValidationError::InstantiationPortTypeMismatch {
                direction: InstantiationPortDirection::Input,
                expected: Type::Bits(16),
                actual: Type::Bits(8),
                ..
            })
        ));
    }

    #[test]
    fn external_instantiation_accepts_aggregate_and_component_ports() {
        let ir = r#"package external_test

fn external_pair(value: (bits[8], bits[16]) id=1) -> (bits[8], bits[16]) {
  ret value: (bits[8], bits[16]) = param(name=value, id=1)
}

top block wrapper(value: (bits[8], bits[16]), result: bits[8]) {
  instantiation external_instance(foreign_function=external_pair, kind=extern)
  value: (bits[8], bits[16]) = input_port(name=value, id=2)
  instantiation_input.3: () = instantiation_input(value, instantiation=external_instance, port_name=value, id=3)
  instantiation_output.4: bits[8] = instantiation_output(instantiation=external_instance, port_name=return.0, id=4)
  result: () = output_port(instantiation_output.4, name=result, id=5)
}
"#;
        let mut parser = Parser::new(ir);
        let package = parser.parse_package().unwrap();
        assert_eq!(validate_package(&package), Ok(()));
    }

    #[test]
    fn instantiation_missing_input_port_fails() {
        let ir = r#"
package inst_test

block add_block(a: bits[32], b: bits[32], x: bits[32], y: bits[32]) {
  a: bits[32] = input_port(name=a, id=1)
  b: bits[32] = input_port(name=b, id=2)
  x: () = output_port(a, name=x, id=3)
  y: () = output_port(b, name=y, id=4)
}

block my_block(in0: bits[32], in1: bits[32], out0: bits[32], out1: bits[32]) {
  instantiation inst_add(block=add_block, kind=block)
  in0: bits[32] = input_port(name=in0, id=5)
  in1: bits[32] = input_port(name=in1, id=6)
  instantiation_input.10: () = instantiation_input(in0, instantiation=inst_add, port_name=a, id=10)
  instantiation_output.12: bits[32] = instantiation_output(instantiation=inst_add, port_name=x, id=12)
  instantiation_output.13: bits[32] = instantiation_output(instantiation=inst_add, port_name=y, id=13)
  out0: () = output_port(instantiation_output.12, name=out0, id=14)
  out1: () = output_port(instantiation_output.13, name=out1, id=15)
}
"#;
        for kind in [
            "kind=block",
            "module_name=external_adder, kind=behavioral_extern_block",
        ] {
            let ir = ir.replace("kind=block", kind);
            let pkg = Parser::new(&ir).parse_package().unwrap();
            assert_eq!(
                validate_package(&pkg),
                Err(ValidationError::MissingInstantiationPorts {
                    func: "my_block".to_string(),
                    instantiation: "inst_add".to_string(),
                    missing: vec!["b".to_string()],
                    direction: InstantiationPortDirection::Input,
                })
            );
        }
    }

    #[test]
    fn instantiation_missing_output_port_fails() {
        let ir = r#"
package inst_test

block add_block(a: bits[32], b: bits[32], x: bits[32], y: bits[32]) {
  a: bits[32] = input_port(name=a, id=1)
  b: bits[32] = input_port(name=b, id=2)
  x: () = output_port(a, name=x, id=3)
  y: () = output_port(b, name=y, id=4)
}

block my_block(in0: bits[32], in1: bits[32], out0: bits[32], out1: bits[32]) {
  instantiation inst_add(block=add_block, kind=block)
  in0: bits[32] = input_port(name=in0, id=5)
  in1: bits[32] = input_port(name=in1, id=6)
  instantiation_input.10: () = instantiation_input(in0, instantiation=inst_add, port_name=a, id=10)
  instantiation_input.11: () = instantiation_input(in1, instantiation=inst_add, port_name=b, id=11)
  instantiation_output.12: bits[32] = instantiation_output(instantiation=inst_add, port_name=x, id=12)
  out0: () = output_port(instantiation_output.12, name=out0, id=14)
  out1: () = output_port(instantiation_output.12, name=out1, id=15)
}
"#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        assert!(matches!(
            validate_package(&pkg),
            Err(ValidationError::MissingInstantiationPorts {
                direction: InstantiationPortDirection::Output,
                ..
            })
        ));
    }
}
