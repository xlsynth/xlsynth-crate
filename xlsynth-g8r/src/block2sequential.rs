// SPDX-License-Identifier: Apache-2.0

//! Lowering from XLS block IR into a state-preserving sequential gate function.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use xlsynth_pir::IrBits;
use xlsynth_pir::block_inline::{
    extract_modeled_block_hierarchy, inline_all_blocks_in_package,
    reject_reachable_opaque_extern_blocks,
};
use xlsynth_pir::block_invoke_inline::BlockInvokeInliner;
use xlsynth_pir::dce::remove_dead_nodes;
use xlsynth_pir::ir::{
    self, Block, InstantiationKind, MemberType, NodeGraph, NodePayload, NodeRef, PackageMember,
    Type,
};
use xlsynth_pir::ir_fn_rm_asserts::bypass_asserts_in_place;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::{get_topological, operands, remap_payload_with};
use xlsynth_pir::ir_value_utils::flatten_ir_value_to_lsb0_bits_for_type;
use xlsynth_pir::ir_verify;

use crate::aig::sequential_gate::{
    canonical_register_d_name, canonical_register_q_name, canonical_transition_name,
    uniquify_transition_port_name,
};
use crate::aig::{
    ClockPort, GateFn, Output, RegisterBinding, RegisterControl, SequentialGateFn,
    SynchronousReset, TransitionInputId, TransitionOutputId,
};
use crate::gatify::ir2gate::{GatifyOptions, gatify};

#[derive(Debug, Clone)]
struct TransitionEndpoint {
    name: String,
    node_ref: NodeRef,
    ty: Type,
}

#[derive(Debug, Clone, Copy)]
struct RegisterWriteRefs {
    arg: NodeRef,
    load_enable: Option<NodeRef>,
    reset: Option<NodeRef>,
}

/// Raw data/control endpoints and bindings for a block's combinational graph.
#[derive(Debug)]
struct TransitionFunction {
    function: ir::Fn,
    endpoints: Vec<TransitionEndpoint>,
    registers: Vec<RegisterBinding>,
    external_input_count: usize,
    clock: Option<ClockPort>,
}

/// Parses and lowers a block, then legalizes its synchronous register controls.
pub fn block_ir_to_sequential_gate_fn(
    block_ir_text: &str,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    block_ir_to_sequential_gate_fn_with_controls(block_ir_text, gatify_options)?
        .legalize_register_controls()
}

/// Inlines and lowers the selected block, then legalizes register controls.
pub fn block_package_to_sequential_gate_fn(
    package: &ir::Package,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    block_package_to_sequential_gate_fn_with_controls(package, gatify_options)?
        .legalize_register_controls()
}

/// Optimizes and lowers the selected block using BX clock inheritance.
/// Each registered instance uses the top clock regardless of its local port
/// name.
pub fn optimize_and_lower_bx_block(
    package: &ir::Package,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    let top = selected_block_name(package)?;
    let has_opaque_instances = package.members.iter().any(|member| {
        matches!(member, PackageMember::Block(block) if block.instantiations.iter().any(|instance| {
            matches!(instance.kind, InstantiationKind::OpaqueExternBlock { .. })
        }))
    });
    let mut package = if has_opaque_instances {
        Cow::Owned(extract_modeled_block_hierarchy(package, &top)?)
    } else {
        Cow::Borrowed(package)
    };
    // Gates have no assertion effects. Drop them on the synthesis copy before
    // XLS tries to separate non-synthesizable logic, which it cannot do for
    // blocks. The optimizer can then remove assertion-only logic as dead code.
    if package.members.iter().any(|member| {
        matches!(member, PackageMember::Block(block) if block.nodes.iter().any(|node| {
            matches!(node.payload, NodePayload::Assert { .. })
        }))
    }) {
        for member in &mut package.to_mut().members {
            if let PackageMember::Block(block) = member {
                bypass_asserts_in_place(&mut block.graph);
            }
        }
    }
    let text = package
        .emit_ir(ir::IrFormat::XLS_COMPATIBLE)
        .map_err(|e| format!("exporting block '{top}' for XLS: {e}"))?;
    let optimized = xlsynth::optimize_ir_text(&text, &top)
        .map_err(|e| format!("optimizing block '{top}': {e}"))?;
    let mut package = Parser::new(&optimized)
        .parse_xls_package()
        .map_err(|e| format!("reading optimized block '{top}': {e}"))?;
    package.set_top_block(&top)?;
    lower_block_package_with_clock_policy(&package, gatify_options, ChildClock::Inherited)?
        .legalize_register_controls()
}

/// Lowers a flattened block, then legalizes its synchronous register controls.
pub fn lower_block_to_sequential_gate_fn(
    block: &Block,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    lower_block_to_sequential_gate_fn_with_controls(block, gatify_options)?
        .legalize_register_controls()
}

/// Parses an XLS IR package and lowers its selected block into a
/// sequential gate function with explicit controls, rejecting asynchronous
/// reset behavior.
pub fn block_ir_to_sequential_gate_fn_with_controls(
    block_ir_text: &str,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    let mut parser = Parser::new(block_ir_text);
    let package = parser
        .parse_and_validate_package()
        .map_err(|e| format!("parse block IR: {e}"))?;
    block_package_to_sequential_gate_fn_with_controls(&package, gatify_options)
}

/// Lowers the selected block in a PIR package, inlining block instantiations
/// first.
pub fn block_package_to_sequential_gate_fn_with_controls(
    package: &ir::Package,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    lower_block_package_with_clock_policy(package, gatify_options, ChildClock::MatchingName)
}

/// Specifies how a registered child's clock is associated with the top clock.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChildClock {
    MatchingName,
    Inherited,
}

/// Validates the hierarchy's clock and reset metadata before flattening it.
fn lower_block_package_with_clock_policy(
    package: &ir::Package,
    gatify_options: GatifyOptions,
    child_clock: ChildClock,
) -> Result<SequentialGateFn, String> {
    let top_name = selected_block_name(package)?;
    reject_reachable_opaque_extern_blocks(package, Some(&top_name))
        .map_err(|error| format!("block2sequential: {error}"))?;
    ir_verify::verify_package(package)
        .map_err(|e| format!("block2sequential: input package validation failed: {e}"))?;
    validate_hierarchical_sequential_metadata(package, &top_name, child_clock)?;
    let mut inlined_package = package.clone();
    inlined_package.top = Some((top_name.clone(), MemberType::Block));
    inline_all_blocks_in_package(&mut inlined_package)
        .map_err(|e| format!("block2sequential: block inlining failed: {e}"))?;
    // The transition function is lowered without a package. Resolve calls
    // while their definitions are still available, bounding loop expansion
    // as in block2sv.
    const MAX_ADDED_NODES: usize = 1 << 24;
    let mut inliner = BlockInvokeInliner::new(&inlined_package)
        .map_err(|e| format!("block2sequential: inlined package validation failed: {e}"))?;
    let block = inliner
        .inline_block_with_unrolling(&top_name, MAX_ADDED_NODES)
        .map_err(|e| format!("block2sequential: call inlining failed: {e}"))?;
    lower_block_to_sequential_gate_fn_with_controls(&block, gatify_options)
}

/// Lowers an already flattened/inlined block into a sequential gate function
/// with explicit controls, rejecting asynchronous reset behavior.
pub fn lower_block_to_sequential_gate_fn_with_controls(
    block: &Block,
    gatify_options: GatifyOptions,
) -> Result<SequentialGateFn, String> {
    block.reject_inouts("block2sequential")?;
    if !block.instantiations.is_empty() {
        return Err(
            "block2sequential: block contains instantiations; lower a package so they can be inlined"
                .to_string(),
        );
    }

    let validation_package = ir::Package {
        name: "block2sequential_validate".to_string(),
        file_table: ir::FileTable::new(),
        members: vec![PackageMember::Block(block.clone())],
        top: Some((block.name.clone(), MemberType::Block)),
    };
    ir_verify::verify_package(&validation_package)
        .map_err(|e| format!("block2sequential: block validation failed: {e}"))?;

    let built = build_transition_function(block)?;
    let mut combinational = gatify(&built.function, gatify_options)
        .map_err(|e| format!("block2sequential: gatify transition function failed: {e}"))?
        .gate_fn;
    split_transition_outputs(&mut combinational, &built.endpoints)?;

    SequentialGateFn::new(
        block.name.clone(),
        combinational,
        (0..built.external_input_count)
            .map(TransitionInputId::new)
            .collect(),
        (0..block.output_ports().count())
            .map(TransitionOutputId::new)
            .collect(),
        built.clock,
        built.registers,
    )
    .map_err(|e| format!("block2sequential: invalid lowered sequential function: {e}"))
}

fn selected_block_name(package: &ir::Package) -> Result<String, String> {
    match &package.top {
        Some((name, MemberType::Block)) => Ok(name.clone()),
        Some((name, MemberType::Function)) => Err(format!(
            "block2sequential: package top '{}' is a function, not a block",
            name
        )),
        None => {
            let block_names: Vec<String> = package
                .members
                .iter()
                .filter_map(|member| match member {
                    PackageMember::Block(block) => Some(block.name.clone()),
                    PackageMember::Function(_) => None,
                })
                .collect();
            match block_names.as_slice() {
                [] => Err("block2sequential: package has no blocks".to_string()),
                [name] => Ok(name.clone()),
                _ => Err(
                    "block2sequential: package has multiple blocks and no top block selection"
                        .to_string(),
                ),
            }
        }
    }
}

/// Rejects explicit child sequential behavior that would be lost during block
/// inlining.
fn validate_hierarchical_sequential_metadata(
    package: &ir::Package,
    top_name: &str,
    child_clock: ChildClock,
) -> Result<(), String> {
    let top_block = get_block(package, top_name)?;
    let mut has_registers_memo = BTreeMap::new();
    let mut has_reset_writes_memo = BTreeMap::new();
    validate_instantiated_sequential_metadata(
        package,
        top_name,
        top_name,
        top_block,
        child_clock,
        &mut has_registers_memo,
        &mut has_reset_writes_memo,
    )
}

fn validate_instantiated_sequential_metadata(
    package: &ir::Package,
    block_name: &str,
    path: &str,
    top_block: &Block,
    clock_policy: ChildClock,
    has_registers_memo: &mut BTreeMap<String, bool>,
    has_reset_writes_memo: &mut BTreeMap<String, bool>,
) -> Result<(), String> {
    let block = get_block(package, block_name)?;
    for instantiation in &block.instantiations {
        let child_block = get_block(package, &instantiation.block)?;
        let child_path = format!("{path}.{}", instantiation.name);

        if subtree_has_registers(package, &instantiation.block, has_registers_memo)? {
            if let Some(child_clock) = child_block.clock_port_name() {
                match top_block.clock_port_name() {
                    Some(top_clock)
                        if clock_policy == ChildClock::MatchingName && child_clock != top_clock =>
                    {
                        return Err(format!(
                            "block2sequential: registered instantiated block '{}' at '{}' declares clock '{}' incompatible with top clock '{}'",
                            instantiation.block, child_path, child_clock, top_clock
                        ));
                    }
                    Some(_) => {
                        // The names match or the caller established clock
                        // inheritance.
                    }
                    None => {
                        return Err(format!(
                            "block2sequential: registered instantiated block '{}' at '{}' declares clock '{}' but the top block has no clock",
                            instantiation.block, child_path, child_clock
                        ));
                    }
                }
            }
        }

        if subtree_has_reset_writes(package, &instantiation.block, has_reset_writes_memo)? {
            if let Some(child_reset) = child_block.reset.as_ref() {
                match top_block.reset.as_ref() {
                    Some(top_reset)
                        if child_reset.asynchronous == top_reset.asynchronous
                            && child_reset.active_low == top_reset.active_low => {}
                    Some(top_reset) => {
                        return Err(format!(
                            "block2sequential: reset-bearing instantiated block '{}' at '{}' declares reset behavior (asynchronous={}, active_low={}) incompatible with top reset behavior (asynchronous={}, active_low={})",
                            instantiation.block,
                            child_path,
                            child_reset.asynchronous,
                            child_reset.active_low,
                            top_reset.asynchronous,
                            top_reset.active_low
                        ));
                    }
                    None => {
                        return Err(format!(
                            "block2sequential: reset-bearing instantiated block '{}' at '{}' declares reset behavior but the top block has no reset metadata",
                            instantiation.block, child_path
                        ));
                    }
                }
            }
        }

        validate_instantiated_sequential_metadata(
            package,
            &instantiation.block,
            &child_path,
            top_block,
            clock_policy,
            has_registers_memo,
            has_reset_writes_memo,
        )?;
    }
    Ok(())
}

fn subtree_has_registers(
    package: &ir::Package,
    block_name: &str,
    memo: &mut BTreeMap<String, bool>,
) -> Result<bool, String> {
    if let Some(has_registers) = memo.get(block_name) {
        return Ok(*has_registers);
    }
    let block = get_block(package, block_name)?;
    let mut has_registers = !block.registers.is_empty();
    for instantiation in &block.instantiations {
        has_registers |= subtree_has_registers(package, &instantiation.block, memo)?;
    }
    memo.insert(block_name.to_string(), has_registers);
    Ok(has_registers)
}

fn subtree_has_reset_writes(
    package: &ir::Package,
    block_name: &str,
    memo: &mut BTreeMap<String, bool>,
) -> Result<bool, String> {
    if let Some(has_reset_writes) = memo.get(block_name) {
        return Ok(*has_reset_writes);
    }
    let block = get_block(package, block_name)?;
    let mut has_reset_writes = block.nodes.iter().any(|node| {
        matches!(
            &node.payload,
            NodePayload::RegisterWrite { reset: Some(_), .. }
        )
    });
    for instantiation in &block.instantiations {
        has_reset_writes |= subtree_has_reset_writes(package, &instantiation.block, memo)?;
    }
    memo.insert(block_name.to_string(), has_reset_writes);
    Ok(has_reset_writes)
}

fn get_block<'a>(package: &'a ir::Package, block_name: &str) -> Result<&'a Block, String> {
    match package.get_block(block_name) {
        Some(block) => Ok(block),
        _ => Err(format!(
            "block2sequential: referenced block '{}' is unavailable",
            block_name
        )),
    }
}

/// Extracts raw data and explicit control endpoints without introducing muxes.
fn build_transition_function(block: &Block) -> Result<TransitionFunction, String> {
    let original_outputs = collect_block_outputs(block);
    let register_writes = collect_register_writes(block)?;
    let input_ports = block.input_ports().collect::<Vec<_>>();
    let external_input_count = input_ports.len();
    let mut used_param_names: BTreeSet<String> = block
        .input_ports()
        .map(|port| block.port_name(port).to_string())
        .collect();
    let mut used_output_names: BTreeSet<String> = BTreeSet::new();
    let mut max_text_id = block
        .nodes
        .iter()
        .map(|node| node.text_id)
        .max()
        .unwrap_or(0);

    let mut transition = ir::Fn {
        graph: NodeGraph::new(&canonical_transition_name(&block.name)),
        params: Vec::new(),
        ret_ty: Type::nil(),
        ret_node_ref: None,
    };
    let mut old_to_new: Vec<Option<NodeRef>> = vec![None; block.nodes.len()];
    old_to_new[0] = Some(NodeRef { index: 0 });
    for old_ref in input_ports {
        let old_node = block.get_node(old_ref);
        let name = block.port_name(old_ref).to_string();
        let new_ref = NodeRef {
            index: transition.nodes.len(),
        };
        transition.params.push(new_ref);
        transition.nodes.push(ir::Node {
            payload: NodePayload::Param,
            name: Some(name),
            ..old_node.clone()
        });
        old_to_new[old_ref.index] = Some(new_ref);
    }

    let mut register_q_refs: BTreeMap<String, (NodeRef, TransitionInputId)> = BTreeMap::new();
    for register in &block.registers {
        max_text_id += 1;
        let q_name = uniquify_transition_port_name(
            &canonical_register_q_name(&register.name),
            &mut used_param_names,
        );
        let q_ref = NodeRef {
            index: transition.nodes.len(),
        };
        transition.params.push(q_ref);
        transition.nodes.push(ir::Node {
            text_id: max_text_id,
            name: Some(q_name),
            ty: register.ty.clone(),
            payload: NodePayload::Param,
            pos: None,
        });
        register_q_refs.insert(
            register.name.clone(),
            (q_ref, TransitionInputId::new(transition.params.len() - 1)),
        );
    }

    for old_ref in get_topological(block) {
        if old_to_new[old_ref.index].is_some() {
            continue;
        }
        let node = block.get_node(old_ref);
        match &node.payload {
            NodePayload::RegisterRead { register } => {
                let (q_ref, _) = register_q_refs.get(register).ok_or_else(|| {
                    format!(
                        "block2sequential: register_read references unknown register '{}'",
                        register
                    )
                })?;
                old_to_new[old_ref.index] = Some(*q_ref);
            }
            NodePayload::RegisterWrite { .. } => {
                // Register writes become named transition outputs below.
            }
            NodePayload::OutputPort { .. } => {
                // A port sink's own value is unit, even when another node uses
                // that value; the external output is taken from its driver.
                let new_ref = NodeRef {
                    index: transition.nodes.len(),
                };
                transition.nodes.push(ir::Node {
                    payload: NodePayload::Tuple(Vec::new()),
                    name: None,
                    ..node.clone()
                });
                old_to_new[old_ref.index] = Some(new_ref);
            }
            NodePayload::InstantiationInput { .. } | NodePayload::InstantiationOutput { .. } => {
                return Err(
                    "block2sequential: instantiation nodes remain after block inlining".to_string(),
                );
            }
            NodePayload::Nil => {
                // Dead nodes have no transition-function meaning.
            }
            _ => {
                for dependency in operands(&node.payload) {
                    if old_to_new[dependency.index].is_none() {
                        return Err(format!(
                            "block2sequential: node {} depends on an unsupported sequential side-effect node",
                            node.text_id
                        ));
                    }
                }
                let payload = remap_payload_with(&node.payload, |(_, dependency)| {
                    old_to_new[dependency.index]
                        .expect("dependencies were checked before payload remapping")
                });
                let new_ref = NodeRef {
                    index: transition.nodes.len(),
                };
                transition.nodes.push(ir::Node {
                    payload,
                    ..node.clone()
                });
                old_to_new[old_ref.index] = Some(new_ref);
            }
        }
    }

    let mut endpoints: Vec<TransitionEndpoint> = Vec::new();
    for output in original_outputs {
        let mapped_ref = old_to_new[output.node_ref.index].ok_or_else(|| {
            format!(
                "block2sequential: external output '{}' refers to an unsupported node",
                output.name
            )
        })?;
        if !used_output_names.insert(output.name.clone()) {
            return Err(format!(
                "block2sequential: duplicate external output name '{}'",
                output.name
            ));
        }
        endpoints.push(TransitionEndpoint {
            node_ref: mapped_ref,
            ..output
        });
    }

    let reset_metadata = block.reset.as_ref();
    let mut pending_registers = Vec::with_capacity(block.registers.len());
    for register in &block.registers {
        let (q_ref, q_input) = *register_q_refs
            .get(&register.name)
            .expect("Q parameter was created for each register");
        let write = register_writes.get(&register.name).copied();
        let d_ref = match write {
            Some(write) => remapped_ref(
                &old_to_new,
                write.arg,
                &format!("register '{}' D", register.name),
            )?,
            None => q_ref,
        };
        let enable = if let Some(load_enable) = write.and_then(|write| write.load_enable) {
            let enable_ref = remapped_ref(
                &old_to_new,
                load_enable,
                &format!("register '{}' load enable", register.name),
            )?;
            Some(RegisterControl {
                signal: TransitionOutputId::new(push_endpoint(
                    &mut endpoints,
                    &mut used_output_names,
                    format!("{}__enable", register.name),
                    enable_ref,
                    Type::Bits(1),
                )),
                active_low: false,
            })
        } else {
            None
        };

        let reset = match (
            write.and_then(|write| write.reset),
            register.reset_value.as_ref(),
        ) {
            (Some(reset_ref), Some(reset_value)) => {
                let reset_metadata = reset_metadata.ok_or_else(|| {
                    format!(
                        "block2sequential: register '{}' has a reset write but the block has no reset metadata",
                        register.name
                    )
                })?;
                if reset_metadata.asynchronous {
                    return Err(format!(
                        "block2sequential: asynchronous reset is not supported for register '{}'",
                        register.name
                    ));
                }
                let reset_ref = remapped_ref(
                    &old_to_new,
                    reset_ref,
                    &format!("register '{}' reset", register.name),
                )?;
                let mut bits = Vec::new();
                flatten_ir_value_to_lsb0_bits_for_type(reset_value, &register.ty, &mut bits)?;
                Some(SynchronousReset {
                    control: RegisterControl {
                        signal: TransitionOutputId::new(push_endpoint(
                            &mut endpoints,
                            &mut used_output_names,
                            format!("{}__reset", register.name),
                            reset_ref,
                            Type::Bits(1),
                        )),
                        active_low: reset_metadata.active_low,
                    },
                    value: IrBits::from_lsb_is_0(&bits),
                })
            }
            (Some(_), None) => {
                return Err(format!(
                    "block2sequential: register '{}' has a reset write but no reset value",
                    register.name
                ));
            }
            (None, Some(_)) => {
                return Err(format!(
                    "block2sequential: register '{}' has a reset value but no reset write",
                    register.name
                ));
            }
            (None, None) => None,
        };

        let d_output_index = push_endpoint(
            &mut endpoints,
            &mut used_output_names,
            canonical_register_d_name(&register.name),
            d_ref,
            register.ty.clone(),
        );

        pending_registers.push(RegisterBinding {
            name: register.name.clone(),
            q: q_input,
            d: TransitionOutputId::new(d_output_index),
            enable,
            reset,
        });
    }

    set_transition_return(&mut transition, &endpoints, &mut max_text_id);
    let transition = remove_dead_nodes(&transition);
    let clock = block.clock_port_name().map(|name| ClockPort {
        name: name.to_string(),
    });
    Ok(TransitionFunction {
        function: transition,
        endpoints,
        registers: pending_registers,
        external_input_count,
        clock,
    })
}

fn collect_block_outputs(block: &Block) -> Vec<TransitionEndpoint> {
    block
        .output_ports()
        .map(|port| TransitionEndpoint {
            name: block.port_name(port).to_string(),
            node_ref: block.output_value(port),
            ty: block.port_type(port).clone(),
        })
        .collect()
}

fn collect_register_writes(block: &Block) -> Result<BTreeMap<String, RegisterWriteRefs>, String> {
    let mut writes = BTreeMap::new();
    for node in &block.nodes {
        if let NodePayload::RegisterWrite {
            arg,
            register,
            load_enable,
            reset,
        } = &node.payload
        {
            let write = RegisterWriteRefs {
                arg: *arg,
                load_enable: *load_enable,
                reset: *reset,
            };
            if writes.insert(register.clone(), write).is_some() {
                return Err(format!(
                    "block2sequential: multiple register writes for '{}'",
                    register
                ));
            }
        }
    }
    Ok(writes)
}

fn remapped_ref(
    old_to_new: &[Option<NodeRef>],
    old_ref: NodeRef,
    context: &str,
) -> Result<NodeRef, String> {
    old_to_new[old_ref.index]
        .ok_or_else(|| format!("block2sequential: {context} refers to an unsupported node"))
}

fn push_endpoint(
    endpoints: &mut Vec<TransitionEndpoint>,
    used_names: &mut BTreeSet<String>,
    preferred_name: String,
    node_ref: NodeRef,
    ty: Type,
) -> usize {
    let name = uniquify_transition_port_name(&preferred_name, used_names);
    let index = endpoints.len();
    endpoints.push(TransitionEndpoint { name, node_ref, ty });
    index
}

fn set_transition_return(
    transition: &mut ir::Fn,
    endpoints: &[TransitionEndpoint],
    max_text_id: &mut usize,
) {
    if endpoints.len() == 1 {
        transition.ret_ty = endpoints[0].ty.clone();
        transition.ret_node_ref = Some(endpoints[0].node_ref);
        return;
    }

    // Keep a real return node even for a stateless block with no outputs.
    // Gatify represents the empty tuple as one zero-width packed output, which
    // split_transition_outputs removes to recover an empty transition
    // interface.
    *max_text_id += 1;
    let ret_ty = Type::Tuple(
        endpoints
            .iter()
            .map(|endpoint| Box::new(endpoint.ty.clone()))
            .collect(),
    );
    let ret_ref = NodeRef {
        index: transition.nodes.len(),
    };
    transition.nodes.push(ir::Node {
        text_id: *max_text_id,
        name: Some("transition_outputs".to_string()),
        ty: ret_ty.clone(),
        payload: NodePayload::Tuple(endpoints.iter().map(|endpoint| endpoint.node_ref).collect()),
        pos: None,
    });
    transition.ret_ty = ret_ty;
    transition.ret_node_ref = Some(ret_ref);
}

fn split_transition_outputs(
    transition: &mut GateFn,
    endpoints: &[TransitionEndpoint],
) -> Result<(), String> {
    if transition.outputs.len() != 1 {
        return Err(format!(
            "block2sequential: gatify produced {} transition outputs, expected one flat output",
            transition.outputs.len()
        ));
    }
    let flat_output = transition.outputs.remove(0).bit_vector;
    let expected_width: usize = endpoints
        .iter()
        .map(|endpoint| endpoint.ty.bit_count())
        .sum();
    if flat_output.get_bit_count() != expected_width {
        return Err(format!(
            "block2sequential: gatify transition output has width {}, expected {}",
            flat_output.get_bit_count(),
            expected_width
        ));
    }

    let mut lsb_start = expected_width;
    for endpoint in endpoints {
        let width = endpoint.ty.bit_count();
        lsb_start -= width;
        transition.outputs.push(Output {
            name: endpoint.name.clone(),
            bit_vector: flat_output.get_lsb_slice(lsb_start, width),
        });
    }
    Ok(())
}
