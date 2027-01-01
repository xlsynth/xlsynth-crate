// SPDX-License-Identifier: Apache-2.0

//! Emits block interfaces, state and combinational logic in flat or pipeline
//! order.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use xlsynth::vast_helpers::{RegisterDefinition, RegisterScope, Reset};
use xlsynth_pir::block_cycles::schedule_for_packed_ports;
use xlsynth_pir::block_inline::{
    HierarchySchedule, extract_modeled_block_hierarchy, inline_all_blocks_with_scheduling,
};
use xlsynth_pir::block_invoke_inline::{
    inline_block_calls_with_unrolling, inline_block_invokes_in_blocks,
};
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{
    Binop, Block, BlockPort, InstantiationKind, MemberType, NodeGraph, NodePayload, NodeRef,
    OpaqueExternPortKind, Package, PackageMember, Register, Type, Unop,
};
use xlsynth_pir::ir_utils::{direct_function_references, get_topological, operands};
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;
use xlsynth_pir::ir_verify::verify_package;
use xlsynth_pir::source_map::SourceIndex;
use xlsynth_pir::{IrFormatPreference, IrValue};
use xlsynth_pir_opt::analysis::known_bits::analyze_scalar_cones;
use xlsynth_vast::{
    Expr, IndexableExpr, LiteralFormat, LogicRef, VastDataType, VastFile, VastFileType, VastModule,
};

use crate::stages::{ChildTimings, Stage, reconstruct_stages};
use crate::{
    AssertionProbe, BlockCodegenError, BlockCodegenOptions, BlockCodegenOutput, Layout,
    ModuleSimulationSignals, SignalSource,
};

/// Holds a packed SystemVerilog value and its expression-inlining information.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Value {
    pub(crate) expr: Expr,
    pub(crate) indexable: Option<IndexableExpr>,
    pub(crate) depth: usize,
    pub(crate) bit_width: Option<usize>,
    pub(crate) static_origin: Option<(IndexableExpr, usize)>,
    pub(crate) array_rank: usize,
}

/// Collects registers whose writes use the same emitted reset expression.
struct ResettableRegisterGroup {
    signal: Expr,
    registers: Vec<RegisterDefinition>,
}

impl Value {
    /// Represents a declared, directly indexable SystemVerilog signal.
    pub(crate) fn signal(signal: LogicRef) -> Self {
        let indexable = signal.to_indexable_expr();
        Self {
            expr: signal.to_expr(),
            indexable: Some(indexable),
            depth: 0,
            bit_width: None,
            static_origin: Some((indexable, 0)),
            array_rank: 0,
        }
    }

    /// Represents an inline expression of the requested nesting depth.
    pub(crate) fn expression(expr: Expr, depth: usize) -> Self {
        Self {
            expr,
            indexable: None,
            depth,
            bit_width: None,
            static_origin: None,
            array_rank: 0,
        }
    }

    /// Preserves the original packed signal for nested, portable part-selects.
    pub(crate) fn static_slice(expr: Expr, source: Self, start: usize, width: usize) -> Self {
        Self {
            expr,
            indexable: None,
            depth: source.depth + 1,
            bit_width: Some(width),
            static_origin: source
                .static_origin
                .map(|(origin, offset)| (origin, offset + start)),
            array_rank: 0,
        }
    }

    /// Returns the indexable signal with this IR array's packed dimensions.
    pub(crate) fn packed_array(&self) -> Result<IndexableExpr, BlockCodegenError> {
        self.indexable
            .filter(|_| self.array_rank != 0)
            .ok_or_else(|| {
                BlockCodegenError::InvalidBlock(
                    "expected a materialized packed-array signal".to_owned(),
                )
            })
    }

    /// Records a known packed width for scalar-index and slice legalization.
    pub(crate) fn with_width(mut self, bit_width: usize) -> Self {
        self.bit_width = Some(bit_width);
        self
    }

    /// Records the dimensions of a declared packed value, keeping bit slices
    /// distinct from array-element selections.
    pub(crate) fn with_type(mut self, mut ty: &Type) -> Self {
        self.bit_width = Some(ty.bit_count());
        self.array_rank = 0;
        while let Type::Array(array) = ty {
            self.array_rank += 1;
            ty = &array.element_type;
        }
        if self.array_rank != 0 {
            self.static_origin = None;
        }
        self
    }
}

/// Extra emitter bookkeeping used only when a source map was requested.
pub(crate) struct SourceEmission {
    pub(crate) emitted: Vec<bool>,
    pub(crate) auxiliary: Vec<(NodeRef, LogicRef)>,
}

/// Builds one module while preserving the source block's interfaces and state.
pub(crate) struct BlockEmitter<'a, 'file> {
    pub(crate) package: &'a Package,
    blocks: &'a BTreeMap<&'a str, &'a Block>,
    aliases: &'a RtlAliases<'a>,
    pub(crate) options: &'a BlockCodegenOptions,
    pub(crate) block: &'a Block,
    pub(crate) file: &'file mut VastFile,
    pub(crate) module: VastModule,
    pub(crate) values: Vec<Option<Value>>,
    pub(crate) sources: Option<SourceEmission>,
    pub(crate) ports: BTreeMap<String, LogicRef>,
    pub(crate) inout_nets: BTreeMap<&'a str, Value>,
    pub(crate) register_refs: BTreeMap<String, LogicRef>,
    pub(crate) users: Vec<Vec<NodeRef>>,
    pub(crate) constant_update_indices: HashMap<NodeRef, usize>,
    pub(crate) names: BTreeSet<String>,
    pub(crate) genvar_names: BTreeMap<usize, String>,
    pub(crate) priority_helpers: BTreeMap<crate::priority::PriorityHelper, String>,
    pub(crate) arithmetic_helpers: BTreeMap<crate::arithmetic::ArithmeticHelper, String>,
    pub(crate) slice_helpers: BTreeMap<crate::slicing::SliceHelper, String>,
    pub(crate) current_stage: Option<usize>,
    /// Connections indexed by instance, then by child port.
    pub(crate) instance_connections: BTreeMap<String, BTreeMap<String, Value>>,
}

/// Selects which allocated signal names to retain after emitting each module.
pub(crate) enum SignalNames<'a> {
    None,
    TopRegisters(&'a mut BTreeMap<String, String>),
    Simulation(&'a mut BTreeMap<String, ModuleSimulationSignals>),
}

/// Use the same port set for alias allocation and declaration validation.
fn emitted_port_names(block: &Block) -> impl Iterator<Item = &str> {
    block.ports.iter().filter_map(|port| match port {
        BlockPort::Clock(clock) => Some(clock.as_str()),
        BlockPort::Input(node) | BlockPort::Output(node) | BlockPort::Inout(node) => {
            (block.port_type(*node).bit_count() != 0).then(|| block.port_name(*node))
        }
    })
}

/// Keep generated identifiers from shadowing types used in declarations and
/// casts.
fn reserve_type_names(
    names: &mut BTreeSet<String>,
    block: &Block,
    blocks: &BTreeMap<&str, &Block>,
    emit_sv_types: bool,
) {
    for instance in &block.instantiations {
        match &instance.kind {
            InstantiationKind::BehavioralExternBlock { input_casts, .. }
            | InstantiationKind::OpaqueExternBlock { input_casts, .. } => {
                for root in input_casts.values().filter_map(|ty| named_type_root(ty)) {
                    names.insert(root.to_owned());
                }
            }
            _ => {
                // Other instances have no external input casts.
            }
        }
    }
    if emit_sv_types {
        let typed_blocks = std::iter::once(block).chain(
            block
                .instantiations
                .iter()
                .filter(|instance| instance.kind == InstantiationKind::Block)
                .map(|instance| blocks[instance.block.as_str()]),
        );
        for block in typed_blocks {
            for port in block
                .input_ports()
                .chain(block.output_ports())
                .chain(block.inout_ports())
            {
                let sv_type = match &block.get_node(port).payload {
                    NodePayload::InputPort { sv_type, .. }
                    | NodePayload::OutputPort { sv_type, .. }
                    | NodePayload::ExtInoutPort { sv_type, .. } => sv_type.as_deref(),
                    _ => unreachable!("verified block data port"),
                };
                if let Some(root) = sv_type.and_then(named_type_root) {
                    names.insert(root.to_owned());
                }
            }
        }
    }
}

/// Inlining qualifies a named check as `child.check` and an unnamed one as
/// `child.node 5`. A stray dot in an otherwise invalid label is not a path.
fn is_qualified_assertion_label(label: &str) -> bool {
    let Some((path, site)) = label.rsplit_once('.') else {
        return false;
    };
    let component = |name: &str| {
        xlsynth_vast::is_system_verilog_simple_identifier(name)
            || xlsynth_vast::is_system_verilog_keyword(name)
    };
    path.split('.').all(component)
        && (component(site)
            || site
                .strip_prefix("node ")
                .is_some_and(|id| !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit())))
}

/// Sparse aliases shared by declarations and their named connections. The
/// emitter continues to look up blocks, ports and instances by their IR names.
#[derive(Default)]
struct RtlAliases<'a> {
    modules: BTreeMap<&'a str, String>,
    ports: BTreeMap<(&'a str, &'a str), String>,
    instances: BTreeMap<(&'a str, &'a str), String>,
    assertions: BTreeMap<(&'a str, &'a str), String>,
}

impl<'a> RtlAliases<'a> {
    /// Reserve fixed names and types before allocating internal aliases,
    /// including declarations that occur later in the file.
    fn new(
        ordered: &[&'a Block],
        emitted: &BTreeSet<&str>,
        top: &str,
        top_module_name: &str,
        blocks: &BTreeMap<&str, &Block>,
        options: &BlockCodegenOptions,
    ) -> Self {
        let mut aliases = Self::default();
        let mut module_names = HashSet::from([top_module_name.to_owned()]);
        for block in ordered {
            if emitted.contains(block.name.as_str()) {
                module_names.extend(
                    block
                        .instantiations
                        .iter()
                        .filter_map(|i| i.rtl_module_name().map(str::to_owned)),
                );
            }
        }
        for &block in ordered {
            let name = block.name.as_str();
            if !emitted.contains(name) {
                continue;
            }
            let ports: HashSet<_> = emitted_port_names(block).collect();
            // Only build a second name set for modules that need an alias.
            // Omitted ports and disabled labels do not occupy RTL names.
            let mut occupied = None;
            let mut allocate = |raw: &str| {
                let names = occupied.get_or_insert_with(|| {
                    let mut names = ports
                        .iter()
                        .copied()
                        .map(str::to_owned)
                        .collect::<BTreeSet<_>>();
                    names.extend(block.instantiations.iter().map(|i| i.name.clone()));
                    names.extend(block.nodes.iter().filter_map(|node| match &node.payload {
                        NodePayload::Assert { label, .. } if options.emit_asserts => {
                            Some(label.clone())
                        }
                        NodePayload::Cover { label, .. } => Some(label.clone()),
                        _ => None,
                    }));
                    reserve_type_names(&mut names, block, blocks, options.emit_sv_types);
                    names
                });
                allocate_identifier(raw, |candidate| names.insert(candidate))
            };
            if name != top && !xlsynth_vast::is_system_verilog_simple_identifier(name) {
                aliases.modules.insert(
                    name,
                    allocate_identifier(name, |candidate| module_names.insert(candidate)),
                );
            }
            // PIR permits a port and an instance to share an identifier.
            // Keep the interface stable and rename the private instance.
            for port in emitted_port_names(block) {
                if name != top && !xlsynth_vast::is_system_verilog_simple_identifier(port) {
                    aliases.ports.insert((name, port), allocate(port));
                }
            }
            for instance in &block.instantiations {
                let local = instance.name.as_str();
                if ports.contains(local)
                    || !xlsynth_vast::is_system_verilog_simple_identifier(local)
                {
                    aliases.instances.insert((name, local), allocate(local));
                }
            }
            if options.emit_asserts {
                // Inlining can bring a qualified assertion site into this
                // module. Preserve ordinary fixed labels and their validation.
                for node in &block.nodes {
                    if let NodePayload::Assert { label, .. } = &node.payload
                        && is_qualified_assertion_label(label)
                    {
                        aliases.assertions.insert((name, label), allocate(label));
                    }
                }
            }
        }
        aliases
    }

    fn module<'s>(&'s self, name: &'s str) -> &'s str {
        self.modules.get(name).map_or(name, String::as_str)
    }

    fn port<'s>(&'s self, block: &'s str, name: &'s str) -> &'s str {
        self.ports.get(&(block, name)).map_or(name, String::as_str)
    }

    fn instance<'s>(&'s self, block: &'s str, name: &'s str) -> &'s str {
        self.instances
            .get(&(block, name))
            .map_or(name, String::as_str)
    }
}

/// Emits a package after validating its selected block top.
pub(crate) fn emit_package(
    package: &Package,
    options: &BlockCodegenOptions,
    mut signal_names: SignalNames<'_>,
    source_map: Option<&mut crate::SourceMap>,
) -> Result<BlockCodegenOutput, BlockCodegenError> {
    let mut source_map = source_map.map(|map| (SourceIndex::new(&map.sources), &mut map.signals));
    let top = select_top(package, options.top.as_deref())?;
    let ordered = blocks_in_dependency_order(package, top)?;
    let blocks: BTreeMap<_, _> = ordered.iter().map(|&b| (b.name.as_str(), b)).collect();
    let emitted = collect_emitted_blocks(&ordered, top);
    let top_module_name = options.module_name.as_deref().unwrap_or(top);
    if options.layout == Layout::Pipeline {
        for &block in &ordered {
            if emitted.contains(block.name.as_str())
                && let Some(instance) = block
                    .instantiations
                    .iter()
                    .find(|instance| instance.kind.is_external_block())
            {
                return Err(BlockCodegenError::NotPipeline(format!(
                    "block `{}` cannot use layout=pipeline with external block instance `{}`; use layout=none",
                    block.name, instance.name
                )));
            }
        }
    }
    for &block in &ordered {
        validate_supported_nodes(block, options.layout, emitted.contains(block.name.as_str()))?;
    }
    verify_package(package).map_err(|error| BlockCodegenError::InvalidBlock(error.to_string()))?;
    for &block in &ordered {
        if emitted.contains(block.name.as_str()) {
            validate_single_register_writes(block)?;
        }
    }
    crate::hierarchy::verify_hierarchy(package, blocks[top])?;
    validate_module_names(&ordered, &emitted, top, top_module_name)?;
    // Resolve identifiers independently of the metadata a caller requests.
    let aliases = RtlAliases::new(&ordered, &emitted, top, top_module_name, &blocks, options);

    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let mut child_timings = ChildTimings::new();
    for block in ordered {
        if !emitted.contains(block.name.as_str()) {
            continue;
        }
        let stages = match options.layout {
            Layout::None => None,
            Layout::Pipeline => Some(reconstruct_stages(
                block,
                &mut child_timings,
                block.name != top,
            )?),
        };
        let module_name = if block.name == top {
            top_module_name
        } else {
            aliases.module(&block.name)
        };
        validate_external_identifier(module_name, "module")?;
        let module = file.add_module(module_name)?;
        let mut emitter = BlockEmitter::new(
            package, &blocks, &aliases, options, block, &mut file, module,
        );
        if source_map.is_some() {
            emitter.sources = Some(SourceEmission {
                emitted: vec![false; block.nodes.len()],
                auxiliary: Vec::new(),
            });
        }
        emitter.emit(stages.as_deref())?;
        if let Some((index, signals)) = &mut source_map
            && let Some(sources) = &emitter.sources
        {
            emitter.record_sources(module_name, index, signals, sources);
        }
        let registers: &mut BTreeMap<_, _> = match &mut signal_names {
            SignalNames::TopRegisters(names) if block.name == top => names,
            SignalNames::Simulation(modules) => {
                let signals = modules.entry(block.name.clone()).or_default();
                signals.instance_names = block
                    .instantiations
                    .iter()
                    .map(|instance| {
                        let rtl_name = aliases.instance(&block.name, &instance.name);
                        (instance.name.clone(), rtl_name.to_owned())
                    })
                    .collect();
                signals.assertion_probes = emitter.emit_assertion_probes()?;
                &mut signals.register_names
            }
            SignalNames::None | SignalNames::TopRegisters(_) => continue,
        };
        registers.extend(
            emitter
                .register_refs
                .into_iter()
                .map(|(name, signal)| (name, emitter.file.logic_ref_name(signal))),
        );
    }

    Ok(BlockCodegenOutput {
        system_verilog: file.emit(),
    })
}

/// Finds modules reached from the top through ordinary block instances.
fn collect_emitted_blocks<'a>(ordered: &[&'a Block], top: &'a str) -> BTreeSet<&'a str> {
    let mut emitted = BTreeSet::from([top]);
    for block in ordered.iter().rev() {
        if emitted.contains(block.name.as_str()) {
            emitted.extend(
                block
                    .instantiations
                    .iter()
                    .filter(|instance| instance.kind == InstantiationKind::Block)
                    .map(|instance| instance.block.as_str()),
            );
        }
    }
    emitted
}

/// Prevents an external RTL reference from binding to a generated module.
fn validate_module_names(
    ordered: &[&Block],
    emitted: &BTreeSet<&str>,
    top: &str,
    top_module_name: &str,
) -> Result<(), BlockCodegenError> {
    let mut module_names = emitted.clone();
    module_names.remove(top);
    if !module_names.insert(top_module_name) {
        return Err(BlockCodegenError::InvalidBlock(format!(
            "top module name `{top_module_name}` conflicts with an instantiated child block; \
             choose a distinct module name"
        )));
    }
    for block in ordered
        .iter()
        .filter(|block| emitted.contains(block.name.as_str()))
    {
        for instance in &block.instantiations {
            if instance.kind.is_external_block() {
                let module_name = instance
                    .rtl_module_name()
                    .expect("external blocks have RTL module names");
                validate_external_identifier(module_name, "module")?;
                if module_names.contains(module_name) {
                    return Err(BlockCodegenError::InvalidBlock(format!(
                        "external module `{module_name}` instantiated as `{}` in block `{}` \
                         conflicts with a generated module",
                        instance.name, block.name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Rejects multiple enabled writes, which PIR permits but codegen cannot emit.
fn validate_single_register_writes(block: &Block) -> Result<(), BlockCodegenError> {
    let mut write_counts = BTreeMap::<&str, usize>::new();
    for node in &block.nodes {
        if let NodePayload::RegisterWrite { register, .. } = &node.payload {
            *write_counts.entry(register.as_str()).or_default() += 1;
        }
    }

    for register in &block.registers {
        // Package verification already established at least one write.
        let writes = write_counts[register.name.as_str()];
        if writes != 1 {
            return Err(BlockCodegenError::InvalidBlock(format!(
                "register `{}` in block `{}` requires exactly one write, found {writes}",
                register.name, block.name
            )));
        }
    }

    Ok(())
}

/// Checks which operations can be analyzed and, for emitted blocks, lowered.
fn validate_supported_nodes(
    block: &Block,
    layout: Layout,
    emitted: bool,
) -> Result<(), BlockCodegenError> {
    if layout == Layout::Pipeline
        && let Some(net) = block.inout_nets.first()
    {
        return Err(BlockCodegenError::NotPipeline(format!(
            "block `{}` cannot use layout=pipeline with inout net `{}`; use layout=none",
            block.name, net.name
        )));
    }
    // VAST indexes packed nets with signed 64-bit constants.
    if block
        .inout_nets
        .iter()
        .map(|n| &n.ty)
        .chain(block.nodes.iter().filter_map(|node| match &node.payload {
            NodePayload::ExtInoutPort { port_type, .. } => Some(port_type),
            _ => None,
        }))
        .any(|ty| {
            ty.checked_bit_count()
                .and_then(|w| i64::try_from(w).ok())
                .is_none()
        })
    {
        return Err(BlockCodegenError::InvalidBlock(format!(
            "inout width in block '{}' exceeds the SystemVerilog emitter's range",
            block.name
        )));
    }
    for node in &block.nodes {
        let (operation, lowering) = match &node.payload {
            NodePayload::Invoke { to_apply, .. } => {
                return Err(unsupported_invoke(block, to_apply));
            }
            NodePayload::CountedFor { .. } if emitted => ("counted_for", "unroll loops"),
            NodePayload::Map { .. } if emitted => ("map", "expand maps"),
            _ => continue,
        };
        return Err(BlockCodegenError::Unsupported(format!(
            "{operation} is not supported in `{}`; {lowering} before block2sv code generation",
            block.name
        )));
    }
    Ok(())
}

/// Identifies a function call that the caller must inline before emission.
pub(crate) fn unsupported_invoke(block: &Block, callee: &str) -> BlockCodegenError {
    BlockCodegenError::Unsupported(format!(
        "block `{}` contains an invoke of `{callee}`. Inline function calls before SystemVerilog emission.",
        block.name
    ))
}

/// Default number of additional IR nodes allowed when preparing a hierarchy
/// with maps or loops.
pub const DEFAULT_MAX_RTL_EXPANSION_NODES: usize = 1 << 24;

/// Checks whether a selected block or a helper it calls contains a loop or map.
fn hierarchy_needs_unrolling<'a>(
    package: &Package,
    blocks: impl IntoIterator<Item = &'a Block>,
) -> Result<bool, BlockCodegenError> {
    let needs_unrolling = |graph: &NodeGraph| {
        graph.nodes.iter().any(|node| {
            matches!(
                node.payload,
                NodePayload::CountedFor { .. } | NodePayload::Map { .. }
            )
        })
    };
    let mut roots = Vec::new();
    for block in blocks {
        if needs_unrolling(block) {
            return Ok(true);
        }
        roots.extend(direct_function_references(block));
    }
    if roots.is_empty() {
        return Ok(false);
    }
    let helpers = reachable_functions_in_dependency_order(package, &roots)
        .map_err(BlockCodegenError::InvalidBlock)?;
    Ok(helpers
        .into_iter()
        .any(|function| needs_unrolling(function)))
}

/// Inlines invokes throughout the selected hierarchy and unrolls maps and
/// counted loops in emitted modules, sharing one node budget.
pub fn inline_invokes_for_codegen(
    package: Package,
    explicit_top: Option<&str>,
) -> Result<Package, BlockCodegenError> {
    inline_invokes_for_codegen_with_limit(package, explicit_top, DEFAULT_MAX_RTL_EXPANSION_NODES)
}

/// Prepares hierarchical RTL with a caller-supplied limit on additional IR
/// nodes.
pub fn inline_invokes_for_codegen_with_limit(
    package: Package,
    explicit_top: Option<&str>,
    max_added_nodes: usize,
) -> Result<Package, BlockCodegenError> {
    prepare_calls_for_codegen(package, explicit_top, false, max_added_nodes)
}

/// Prepares a single flat RTL block, using behavioral models for external
/// blocks.
pub fn flatten_block_for_codegen(
    package: &Package,
    top: &str,
) -> Result<Package, BlockCodegenError> {
    flatten_block_for_codegen_with_limit(package, top, DEFAULT_MAX_RTL_EXPANSION_NODES)
}

/// Prepares flat RTL with a caller-supplied limit that accounts for every
/// expanded instance.
pub fn flatten_block_for_codegen_with_limit(
    package: &Package,
    top: &str,
    max_added_nodes: usize,
) -> Result<Package, BlockCodegenError> {
    let hierarchy =
        extract_modeled_block_hierarchy(package, top).map_err(BlockCodegenError::InvalidBlock)?;
    let mut expanded = prepare_calls_for_codegen(hierarchy, Some(top), true, max_added_nodes)?;
    // Resolve helper return fields before connecting ports between instances.
    inline_all_blocks_with_scheduling(&mut expanded, HierarchySchedule::TupleFields)
        .map_err(BlockCodegenError::InvalidBlock)?;
    Ok(expanded)
}

/// Prepare a hierarchy from [`extract_modeled_block_hierarchy`] for a simulator
/// that elaborates one copy per instance and schedules whole RTL signals.
/// Expand calls once per definition. When unrolling maps or counted loops,
/// charge the node budget for every elaborated instance.
///
/// Feedback across a packed tuple port may require inlining the whole
/// hierarchy. In that case, child resets must connect directly to parent
/// inputs and agree on the reset port, polarity and timing after inlining.
/// This preparation handles tuple fields only. It does not resolve feedback
/// through independent bit ranges of a single signal.
pub fn prepare_block_for_simulation(
    mut hierarchy: Package,
    max_added_nodes: usize,
) -> Result<Package, BlockCodegenError> {
    for member in &mut hierarchy.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        block
            .reject_inouts("RTL simulation")
            .map_err(BlockCodegenError::InvalidBlock)?;
        for instance in &mut block.instantiations {
            if matches!(
                instance.kind,
                InstantiationKind::BehavioralExternBlock { .. }
            ) {
                // Simulate the linked model, including any state in its
                // children.
                instance.kind = InstantiationKind::Block;
            }
        }
    }
    let expanded = prepare_calls_for_codegen(hierarchy, None, true, max_added_nodes)?;
    schedule_for_packed_ports(expanded).map_err(BlockCodegenError::InvalidBlock)
}

/// Charges each expanded definition for the copies it contributes to the RTL.
fn prepare_calls_for_codegen(
    package: Package,
    explicit_top: Option<&str>,
    charge_per_instance: bool,
    max_added_nodes: usize,
) -> Result<Package, BlockCodegenError> {
    let top = select_top(&package, explicit_top)?;
    let blocks = blocks_in_dependency_order(&package, top)?;
    let copies = if charge_per_instance {
        let mut copies = BTreeMap::from([(top, 1usize)]);
        // Visit parents first so each child inherits the full multiplicity of
        // every enclosing instance. Saturation still exceeds the node budget.
        for block in blocks.iter().rev() {
            let parent_copies = copies[block.name.as_str()];
            for child in block
                .instantiations
                .iter()
                .filter_map(|i| i.referenced_block())
            {
                let count = copies.entry(child).or_default();
                *count = count.saturating_add(parent_copies);
            }
        }
        copies
    } else {
        collect_emitted_blocks(&blocks, top)
            .into_iter()
            .map(|name| (name, 1))
            .collect()
    };
    if !hierarchy_needs_unrolling(
        &package,
        blocks
            .iter()
            .copied()
            .filter(|b| copies.contains_key(b.name.as_str())),
    )? {
        let names = blocks.iter().map(|b| b.name.clone()).collect::<Vec<_>>();
        return inline_block_invokes_in_blocks(package, &names)
            .map_err(BlockCodegenError::InvalidBlock);
    }
    let block_copies = blocks
        .into_iter()
        .map(|b| {
            (
                b.name.clone(),
                copies.get(b.name.as_str()).copied().unwrap_or(0),
            )
        })
        .collect::<Vec<_>>();
    inline_block_calls_with_unrolling(package, &block_copies, max_added_nodes)
        .map_err(BlockCodegenError::InvalidBlock)
}

/// Selects the explicitly requested, marked, or uniquely available block.
fn select_top<'a>(
    package: &'a Package,
    explicit_top: Option<&str>,
) -> Result<&'a str, BlockCodegenError> {
    let blocks = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some(block.name.as_str()),
            PackageMember::Function(_) => None,
        })
        .collect::<Vec<_>>();

    if let Some(requested) = explicit_top {
        return blocks
            .into_iter()
            .find(|name| *name == requested)
            .ok_or_else(|| {
                BlockCodegenError::TopSelection(format!(
                    "requested top block `{requested}` does not exist"
                ))
            });
    }

    if let Some((name, MemberType::Block)) = &package.top {
        return blocks
            .into_iter()
            .find(|candidate| candidate == &name.as_str())
            .ok_or_else(|| {
                BlockCodegenError::TopSelection(format!(
                    "package top block `{name}` does not exist"
                ))
            });
    }

    match blocks.as_slice() {
        [only] => Ok(only),
        [] => Err(BlockCodegenError::TopSelection(
            "package contains no block suitable for SystemVerilog generation".to_owned(),
        )),
        _ => Err(BlockCodegenError::TopSelection(format!(
            "package contains multiple blocks ({}) without a block top; specify --top",
            blocks.join(", ")
        ))),
    }
}

/// Orders child blocks and behavioral models before blocks that reference them.
fn blocks_in_dependency_order<'a>(
    package: &'a Package,
    top: &'a str,
) -> Result<Vec<&'a Block>, BlockCodegenError> {
    let mut ordered = Vec::new();
    collect_dependencies(
        package,
        top,
        &mut ordered,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
    )?;
    Ok(ordered)
}

/// Visits instantiated blocks in declaration order for deterministic analysis
/// and emission.
fn collect_dependencies<'a>(
    package: &'a Package,
    name: &'a str,
    ordered: &mut Vec<&'a Block>,
    visited: &mut BTreeSet<&'a str>,
    visiting: &mut BTreeSet<&'a str>,
) -> Result<(), BlockCodegenError> {
    if visited.contains(name) {
        return Ok(());
    }
    if !visiting.insert(name) {
        return Err(BlockCodegenError::InvalidBlock(format!(
            "block instantiation cycle includes `{name}`"
        )));
    }
    let block = package
        .members
        .iter()
        .find_map(|member| match member {
            PackageMember::Block(block) if block.name == name => Some(block),
            _ => None,
        })
        .ok_or_else(|| {
            BlockCodegenError::InvalidBlock(format!(
                "instantiated block `{name}` does not exist in the package"
            ))
        })?;

    for instance in &block.instantiations {
        if let Some(child_name) = instance.referenced_block() {
            collect_dependencies(package, child_name, ordered, visited, visiting)?;
        }
    }
    visiting.remove(name);
    visited.insert(name);
    ordered.push(block);
    Ok(())
}

impl<'a, 'file> BlockEmitter<'a, 'file> {
    /// Creates an emitter before constructing the module's public ports.
    fn new(
        package: &'a Package,
        blocks: &'a BTreeMap<&'a str, &'a Block>,
        aliases: &'a RtlAliases<'a>,
        options: &'a BlockCodegenOptions,
        block: &'a Block,
        file: &'file mut VastFile,
        module: VastModule,
    ) -> Self {
        let mut users = vec![Vec::new(); block.nodes.len()];
        let mut update_indices = Vec::new();
        for (index, node) in block.nodes.iter().enumerate() {
            if let NodePayload::ArrayUpdate { indices, .. } = &node.payload {
                update_indices.extend_from_slice(indices);
            }
            for operand in operands(&node.payload) {
                users[operand.index].push(NodeRef { index });
            }
        }
        Self {
            package,
            blocks,
            aliases,
            options,
            block,
            file,
            module,
            values: vec![None; block.nodes.len()],
            sources: None,
            ports: BTreeMap::new(),
            inout_nets: BTreeMap::new(),
            register_refs: BTreeMap::new(),
            users,
            constant_update_indices: constant_update_indices(block, &update_indices),
            names: BTreeSet::new(),
            genvar_names: BTreeMap::new(),
            priority_helpers: BTreeMap::new(),
            arithmetic_helpers: BTreeMap::new(),
            slice_helpers: BTreeMap::new(),
            current_stage: None,
            instance_connections: BTreeMap::new(),
        }
    }

    /// Emits ports, logic, state, output assignments, and child instances.
    fn emit(&mut self, stages: Option<&[Stage]>) -> Result<(), BlockCodegenError> {
        self.reserve_fixed_names()?;
        self.emit_ports()?;
        self.emit_arithmetic_helpers()?;
        self.emit_slice_helpers()?;
        self.emit_priority_helpers(self.block)?;
        match stages {
            None => self.emit_flat()?,
            Some(stages) => self.emit_pipeline(stages)?,
        }
        self.emit_outputs()?;
        self.emit_instantiations()?;
        Ok(())
    }

    /// Allocate probes last so they never displace ordinary RTL signals.
    /// Walk the original node order, independent of emission or stage order.
    fn emit_assertion_probes(&mut self) -> Result<Vec<AssertionProbe>, BlockCodegenError> {
        let mut probes = Vec::new();
        for (index, node) in self.block.nodes.iter().enumerate() {
            let NodePayload::Assert { activate, .. } = &node.payload else {
                continue;
            };
            let predicate = self.required_value(*activate)?.expr;
            let name = self.unique_name(&format!("__assert_probe_{}", probes.len()));
            let ty = self.bits_type(1)?;
            let wire = self.file.add_wire(self.module, &name, &ty)?;
            let assignment = self
                .file
                .make_continuous_assignment(&wire.to_expr(), &predicate);
            self.file
                .add_member_continuous_assignment(self.module, assignment);
            probes.push(AssertionProbe {
                node: NodeRef { index },
                signal: name,
            });
        }
        if !probes.is_empty() && self.options.layout == Layout::None {
            self.file.hoist_module_declarations(self.module, 0);
        }
        Ok(probes)
    }

    /// Record a declaration or side effect when it is actually emitted. Inline
    /// operands count only once some emitted RTL consumes them.
    pub(crate) fn mark_emitted(&mut self, node: NodeRef) {
        let Some(sources) = &mut self.sources else {
            return;
        };
        let mut pending = vec![node];
        while let Some(node) = pending.pop() {
            if std::mem::replace(&mut sources.emitted[node.index], true) {
                continue;
            }
            pending.extend(operands(&self.block.get_node(node).payload));
        }
    }

    /// Record the SV names chosen for this module and their BX sources.
    fn record_sources(
        &self,
        module: &str,
        index: &SourceIndex<'_>,
        signals: &mut Vec<SignalSource>,
        sources: &SourceEmission,
    ) {
        let record = |node: &xlsynth_pir::ir::Node, expression| SignalSource {
            module: module.to_owned(),
            node_id: node.text_id,
            expression,
            positions: node.pos.clone().unwrap_or_default(),
            source_ids: index.resolve(&self.package.file_table, node),
        };
        for (i, node) in self.block.nodes.iter().enumerate() {
            let expression = match &node.payload {
                NodePayload::Nil => continue,
                NodePayload::OutputPort { name, .. } => {
                    self.ports.get(name).map(|r| self.file.logic_ref_name(*r))
                }
                NodePayload::RegisterWrite { register, .. } => self
                    .register_refs
                    .get(register)
                    .map(|r| self.file.logic_ref_name(*r)),
                _ if sources.emitted[i] => self.values[i]
                    .as_ref()
                    .map(|v| self.file.emit_expression(&v.expr)),
                _ => None,
            };
            signals.push(record(node, expression));
        }
        for &(node_ref, signal) in &sources.auxiliary {
            let node = self.block.get_node(node_ref);
            signals.push(record(node, Some(self.file.logic_ref_name(signal))));
        }
    }

    /// Return the legal statement label while preserving the original probe
    /// site.
    pub(crate) fn assertion_label<'s>(&'s self, label: &'s str) -> &'s str {
        self.aliases
            .assertions
            .get(&(self.block.name.as_str(), label))
            .map_or(label, String::as_str)
    }

    /// Rejects conflicting fixed identifiers and protects them from generated
    /// declarations throughout this module, regardless of emission order.
    fn reserve_fixed_names(&mut self) -> Result<(), BlockCodegenError> {
        let mut fixed_names = BTreeMap::new();
        let mut reserve = |name: &str, kind: &'static str| {
            validate_external_identifier(name, kind)?;
            if let Some(previous) = fixed_names.insert(name.to_owned(), kind) {
                return Err(BlockCodegenError::InvalidBlock(format!(
                    "SystemVerilog name collision in block `{}`: `{name}` is used by both {previous} and {kind}",
                    self.block.name
                )));
            }
            Ok(())
        };
        for port in emitted_port_names(self.block) {
            reserve(self.aliases.port(&self.block.name, port), "port")?;
        }
        for instance in &self.block.instantiations {
            reserve(
                self.aliases.instance(&self.block.name, &instance.name),
                "instance",
            )?;
        }
        for node in &self.block.nodes {
            match &node.payload {
                NodePayload::Assert { label, .. }
                    if self.options.emit_asserts && !label.is_empty() =>
                {
                    reserve(self.assertion_label(label), "assertion label")?;
                }
                NodePayload::Cover { label, .. } => reserve(label, "coverage label")?,
                _ => {
                    // Other nodes have generated names or introduce no fixed
                    // declaration in the module scope.
                }
            }
        }
        self.names.extend(fixed_names.into_keys());
        reserve_type_names(
            &mut self.names,
            self.block,
            self.blocks,
            self.options.emit_sv_types,
        );
        Ok(())
    }

    /// Emits representable ports in the source block's original header order.
    fn emit_ports(&mut self) -> Result<(), BlockCodegenError> {
        for port in &self.block.ports {
            let (name, ir_type, sv_type) = match port {
                BlockPort::Clock(name) => (name.as_str(), &Type::Bits(1), None),
                BlockPort::Input(node) | BlockPort::Output(node) | BlockPort::Inout(node) => {
                    let sv_type = match &self.block.get_node(*node).payload {
                        NodePayload::InputPort { sv_type, .. }
                        | NodePayload::OutputPort { sv_type, .. }
                        | NodePayload::ExtInoutPort { sv_type, .. } => sv_type.as_deref(),
                        _ => unreachable!("verified block data port"),
                    };
                    (
                        self.block.port_name(*node),
                        self.block.port_type(*node),
                        sv_type,
                    )
                }
            };
            if self.ports.contains_key(name) {
                continue;
            }
            let width = ir_type.bit_count();
            if width == 0 {
                continue;
            }
            let rtl_name = self.aliases.port(&self.block.name, name);
            validate_external_identifier(rtl_name, "port")?;
            let data_type = self.declared_data_type(ir_type, sv_type)?;
            let signal = match port {
                BlockPort::Inout(_) => self.file.add_inout(self.module, rtl_name, &data_type)?,
                BlockPort::Output(_) => {
                    self.file
                        .add_logic_output(self.module, rtl_name, &data_type)?
                }
                BlockPort::Input(_) | BlockPort::Clock(_) => {
                    self.file
                        .add_logic_input(self.module, rtl_name, &data_type)?
                }
            };
            self.ports.insert(name.to_owned(), signal);
            match port {
                BlockPort::Input(node) | BlockPort::Output(node) | BlockPort::Inout(node) => {
                    self.mark_emitted(*node)
                }
                BlockPort::Clock(_) => { /* The clock has no IR value node. */ }
            }
        }

        self.emit_inout_nets()?;
        for (index, node) in self.block.nodes.iter().enumerate() {
            match &node.payload {
                NodePayload::InputPort { name, sv_type } => {
                    if let Some(&signal) = self.ports.get(name) {
                        let value = Value::signal(signal);
                        self.values[index] =
                            Some(if self.options.emit_sv_types && sv_type.is_some() {
                                value.with_width(node.ty.bit_count())
                            } else {
                                value.with_type(&node.ty)
                            });
                    }
                }
                NodePayload::ExtInoutRead { net } => {
                    self.values[index] = Some(self.inout_nets[net.as_str()]);
                    self.mark_emitted(NodeRef { index });
                }
                _ => {
                    // Other values are computed in topological order.
                }
            }
        }
        Ok(())
    }

    /// Chooses a declared SystemVerilog type, including optional external
    /// types.
    fn declared_data_type(
        &mut self,
        ty: &Type,
        sv_type: Option<&str>,
    ) -> Result<VastDataType, BlockCodegenError> {
        if self.options.emit_sv_types
            && let Some(sv_type) = sv_type
        {
            self.external_data_type(sv_type)
        } else {
            self.value_type(ty)
        }
    }

    /// Represents an SV type named or declared by a port annotation.
    fn external_data_type(&mut self, name: &str) -> Result<VastDataType, BlockCodegenError> {
        let text = skip_sv_type_trivia(name);
        if is_inline_type(text) {
            return Ok(self.file.make_inline_type(text));
        }
        let parts = named_type_parts(text).ok_or_else(|| {
            BlockCodegenError::InvalidBlock(format!("invalid SystemVerilog type `{name}`"))
        })?;
        let (ty, scope) = parts.split_last().expect("named type has an identifier");
        if scope.is_empty() {
            Ok(self.file.make_extern_type(ty)?)
        } else {
            Ok(self.file.make_extern_package_type(&scope.join("::"), ty)?)
        }
    }

    /// Casts to a named destination type when SV requires an explicit
    /// conversion.
    fn cast_port_value(
        &mut self,
        value: Expr,
        sv_type: Option<&str>,
    ) -> Result<Expr, BlockCodegenError> {
        let Some(name) = sv_type.filter(|_| self.options.emit_sv_types) else {
            return Ok(value);
        };
        if named_type_root(name).is_none() {
            return Ok(value);
        }
        let ty = self.external_data_type(name)?;
        Ok(self.file.make_type_cast(&ty, &value)?)
    }

    /// Emits existing register state and ordinary dependency-ordered logic.
    fn emit_flat(&mut self) -> Result<(), BlockCodegenError> {
        let start = self.file.module_member_count(self.module);
        self.bind_input_ports()?;
        for register in &self.block.registers {
            self.declare_register(register)?;
        }
        let mut writes = Vec::new();
        for node_ref in get_topological(self.block) {
            match &self.block.get_node(node_ref).payload {
                NodePayload::Nil
                | NodePayload::InputPort { .. }
                | NodePayload::ExtInoutRead { .. }
                | NodePayload::ExtInoutPort { .. }
                | NodePayload::OutputPort { .. } => {
                    // Reserved nodes and parameters are represented by module
                    // ports.
                }
                NodePayload::RegisterRead { register } => {
                    if let Some(signal) = self.register_refs.get(register).copied() {
                        self.values[node_ref.index] =
                            Some(Value::signal(signal).with_type(self.block.get_node_ty(node_ref)));
                        self.mark_emitted(node_ref);
                    }
                }
                NodePayload::RegisterWrite { .. } => writes.push(node_ref),
                _ => self.emit_node(node_ref)?,
            }
        }
        self.emit_register_groups(&writes)?;
        self.file.hoist_module_declarations(self.module, start);
        Ok(())
    }

    /// Emits register-delimited comments without altering sequential behavior.
    fn emit_pipeline(&mut self, stages: &[Stage]) -> Result<(), BlockCodegenError> {
        let mut emitted_visible_stage = false;
        for (stage_index, stage) in stages.iter().enumerate() {
            self.current_stage = Some(stage_index);
            let visible =
                !stage.combinational_nodes.is_empty() || !stage.register_writes.is_empty();
            if visible {
                if emitted_visible_stage {
                    let blank = self.file.make_blank_line();
                    self.file.add_member_blank_line(self.module, blank);
                }
                let comment = self
                    .file
                    .make_comment(&format!("===== Pipe stage {stage_index}:"));
                self.file.add_member_comment(self.module, comment);
                emitted_visible_stage = true;
            }
            self.emit_stage(stage, stage_index)?;
        }
        self.current_stage = None;
        Ok(())
    }

    /// Emits one reconstructed stage and the registers written at its end.
    fn emit_stage(&mut self, stage: &Stage, stage_index: usize) -> Result<(), BlockCodegenError> {
        for &node_ref in &stage.register_reads {
            if let NodePayload::RegisterRead { register } = &self.block.get_node(node_ref).payload {
                if let Some(signal) = self.register_refs.get(register).copied() {
                    self.values[node_ref.index] =
                        Some(Value::signal(signal).with_type(self.block.get_node_ty(node_ref)));
                    self.mark_emitted(node_ref);
                }
            }
        }
        let start = self.file.module_member_count(self.module);
        if stage_index == 0 {
            self.bind_input_ports()?;
        }
        for &node_ref in &stage.combinational_nodes {
            self.emit_node(node_ref)?;
        }
        self.file.hoist_module_declarations(self.module, start);
        if !stage.register_writes.is_empty() {
            let blank = self.file.make_blank_line();
            self.file.add_member_blank_line(self.module, blank);
            let comment = self
                .file
                .make_comment(&format!("Registers for pipe stage {stage_index}:"));
            self.file.add_member_comment(self.module, comment);
            for &node_ref in &stage.register_writes {
                if let NodePayload::RegisterWrite { register, .. } =
                    &self.block.get_node(node_ref).payload
                {
                    let definition = self
                        .block
                        .registers
                        .iter()
                        .find(|definition| definition.name == *register)
                        .ok_or_else(|| {
                            BlockCodegenError::InvalidBlock(format!(
                                "register `{register}` has no declaration in block `{}`",
                                self.block.name
                            ))
                        })?;
                    self.declare_register(definition)?;
                }
            }
            self.emit_register_groups(&stage.register_writes)?;
        }
        Ok(())
    }

    /// Declares one representable packed register and remembers its signal.
    fn declare_register(&mut self, register: &Register) -> Result<(), BlockCodegenError> {
        if register.ty.bit_count() == 0 || self.register_refs.contains_key(&register.name) {
            return Ok(());
        }
        let data_type = self.value_type(&register.ty)?;
        let name = self.unique_name(&register.name);
        let signal = self.file.add_logic(self.module, &name, &data_type)?;
        self.register_refs.insert(register.name.clone(), signal);
        Ok(())
    }

    /// Groups resettable and non-resettable registers by their existing clock.
    fn emit_register_groups(&mut self, writes: &[NodeRef]) -> Result<(), BlockCodegenError> {
        let mut resettable = Vec::new();
        let mut ordinary = Vec::new();
        for &node_ref in writes {
            let NodePayload::RegisterWrite {
                arg,
                register,
                load_enable,
                reset,
            } = &self.block.get_node(node_ref).payload
            else {
                continue;
            };
            let Some(&signal) = self.register_refs.get(register) else {
                continue;
            };
            self.mark_emitted(node_ref);
            let definition = self
                .block
                .registers
                .iter()
                .find(|definition| definition.name == *register)
                .expect("verified register write has a declaration");
            let next = self.required_value(*arg)?.expr;
            let enable = load_enable
                .map(|node| self.required_value(node).map(|value| value.expr))
                .transpose()?;
            let reset_signal = reset
                .map(|node| self.required_value(node).map(|value| value.expr))
                .transpose()?;
            let reset_value = if reset_signal.is_some() {
                definition
                    .reset_value
                    .as_ref()
                    .map(|value| self.literal(value, &definition.ty))
                    .transpose()?
                    .flatten()
            } else {
                None
            };
            let register = RegisterDefinition {
                reg: signal.to_expr(),
                next,
                reset_value,
                enable,
            };
            if let Some(signal) = reset_signal {
                resettable.push((signal, register));
            } else {
                ordinary.push(register);
            }
        }
        if ordinary.is_empty() && resettable.is_empty() {
            return Ok(());
        }
        let clock_name = self.block.clock_port_name().ok_or_else(|| {
            BlockCodegenError::InvalidBlock(format!(
                "block `{}` has registers but no clock port",
                self.block.name
            ))
        })?;
        let clock = self
            .ports
            .get(clock_name)
            .ok_or_else(|| {
                BlockCodegenError::InvalidBlock(format!(
                    "block `{}` has no declared clock port `{clock_name}`",
                    self.block.name
                ))
            })?
            .to_expr();

        if !ordinary.is_empty() {
            xlsynth::vast_helpers::add_registers(
                &clock,
                None,
                &ordinary,
                RegisterScope::Module(self.module),
                self.file,
                self.options.register_codegen_options.as_ref(),
            )?;
        }
        if !resettable.is_empty() {
            let reset_metadata = self.block.reset.as_ref().ok_or_else(|| {
                BlockCodegenError::InvalidBlock(format!(
                    "block `{}` has resettable registers but no reset metadata",
                    self.block.name
                ))
            })?;
            let mut groups = Vec::<ResettableRegisterGroup>::new();
            for (signal, register) in resettable {
                if let Some(group) = groups.iter_mut().find(|group| group.signal == signal) {
                    group.registers.push(register);
                } else {
                    groups.push(ResettableRegisterGroup {
                        signal,
                        registers: vec![register],
                    });
                }
            }
            for group in groups {
                let reset = Reset {
                    signal: group.signal,
                    active_low: reset_metadata.active_low,
                };
                if reset_metadata.asynchronous {
                    if let Some(options) = &self.options.register_codegen_options {
                        let requires_enable = group
                            .registers
                            .iter()
                            .any(|register| register.enable.is_some());
                        if options.reg_with_reset_template.is_some()
                            || (requires_enable
                                && options.reg_with_reset_with_en_template.is_some())
                        {
                            return Err(BlockCodegenError::Unsupported(format!(
                                concat!(
                                    "block `{}` has asynchronous reset; custom reset-register ",
                                    "templates cannot guarantee the required reset edge semantics"
                                ),
                                self.block.name
                            )));
                        }
                    }
                    self.emit_asynchronous_registers(&clock, reset, &group.registers)?;
                } else {
                    xlsynth::vast_helpers::add_registers(
                        &clock,
                        Some(reset),
                        &group.registers,
                        RegisterScope::Module(self.module),
                        self.file,
                        self.options.register_codegen_options.as_ref(),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Emits an asynchronous reset edge with reset priority over load enables.
    fn emit_asynchronous_registers(
        &mut self,
        clock: &Expr,
        reset: Reset,
        registers: &[RegisterDefinition],
    ) -> Result<(), BlockCodegenError> {
        let clock_edge = self.file.make_pos_edge(clock);
        let reset_edge = if reset.active_low {
            self.file.make_neg_edge(&reset.signal)
        } else {
            self.file.make_pos_edge(&reset.signal)
        };
        let always = self
            .file
            .add_always_ff(self.module, &[&clock_edge, &reset_edge])?;
        let body = self.file.statement_block(always);
        let condition = if reset.active_low {
            self.file.make_logical_not(&reset.signal)
        } else {
            reset.signal
        };
        let conditional = self.file.block_add_cond(body, &condition);
        let reset_body = self.file.conditional_then_block(conditional);
        let update_body = self.file.conditional_add_else(conditional);
        for register in registers {
            let reset_value = register
                .reset_value
                .expect("resettable register group requires reset values");
            self.file
                .block_add_nonblocking_assignment(reset_body, &register.reg, &reset_value);
            let next = if let Some(enable) = register.enable {
                self.file
                    .make_ternary(&enable, &register.next, &register.reg)
            } else {
                register.next
            };
            self.file
                .block_add_nonblocking_assignment(update_body, &register.reg, &next);
        }
        Ok(())
    }

    /// Connects representable output ports after their driving logic exists.
    fn emit_outputs(&mut self) -> Result<(), BlockCodegenError> {
        for port in self.block.output_ports() {
            let name = self.block.port_name(port);
            let node_ref = self.block.output_value(port);
            let Some(signal) = self.ports.get(name).copied() else {
                continue;
            };
            let value = self.required_value(node_ref)?;
            let NodePayload::OutputPort { sv_type, .. } = &self.block.get_node(port).payload else {
                unreachable!("verified block output")
            };
            let expr = self.cast_port_value(value.expr, sv_type.as_deref())?;
            let target = signal.to_expr();
            let target = if self.options.emit_sv_types
                && sv_type.as_deref().is_some_and(is_inline_enum_type)
            {
                // An anonymous enum has no name available for a cast; a packed
                // concatenation assignment writes its bits without conversion.
                self.file.make_concat(&[&target])
            } else {
                target
            };
            let assignment = self.file.make_continuous_assignment(&target, &expr);
            self.file
                .add_member_continuous_assignment(self.module, assignment);
        }
        Ok(())
    }

    /// Emits deterministic child connections after all connection nodes exist.
    fn emit_instantiations(&mut self) -> Result<(), BlockCodegenError> {
        if self.block.instantiations.is_empty() {
            return Ok(());
        }
        if self.options.layout == Layout::Pipeline {
            let blank = self.file.make_blank_line();
            self.file.add_member_blank_line(self.module, blank);
            let comment = self.file.make_comment("===== Instantiations");
            self.file.add_member_comment(self.module, comment);
        }

        let empty_bindings = BTreeMap::new();
        for instance in &self.block.instantiations {
            let instance_name = self.aliases.instance(&self.block.name, &instance.name);
            validate_external_identifier(instance_name, "instance")?;
            let mut instance_connections = self
                .instance_connections
                .remove(&instance.name)
                .unwrap_or_default();
            if self.options.emit_sv_types && instance.kind == InstantiationKind::Block {
                let child = self.blocks[instance.block.as_str()];
                for input in child.input_ports() {
                    let NodePayload::InputPort { name, sv_type } = &child.get_node(input).payload
                    else {
                        unreachable!("verified child input")
                    };
                    if let Some(sv_type) = sv_type.as_deref() {
                        if is_inline_enum_type(sv_type) {
                            return Err(BlockCodegenError::InvalidBlock(format!(
                                "input `{name}` of instance `{}` uses an anonymous SystemVerilog enum; use a named typedef so the parent can cast its connection",
                                instance.name
                            )));
                        }
                        if let Some(value) = instance_connections.get_mut(name) {
                            value.expr = self.cast_port_value(value.expr, Some(sv_type))?;
                        }
                    }
                }
            }
            let mut connections = instance_connections
                .into_iter()
                .map(|(port, value)| (port, value.expr))
                .collect::<Vec<_>>();

            let Some(module_name) = instance.rtl_module_name() else {
                self.emit_external_instantiation(instance, instance_name, &connections)?;
                continue;
            };
            let module_name = if instance.kind == InstantiationKind::Block {
                self.aliases.module(module_name)
            } else {
                module_name
            };
            let (parameters, input_casts) = match &instance.kind {
                InstantiationKind::BehavioralExternBlock {
                    parameters,
                    input_casts,
                    ..
                }
                | InstantiationKind::OpaqueExternBlock {
                    parameters,
                    input_casts,
                    ..
                } => (parameters, input_casts),
                InstantiationKind::Block | InstantiationKind::Extern => {
                    (&empty_bindings, &empty_bindings)
                }
            };
            let (clock, order) =
                if let InstantiationKind::OpaqueExternBlock { ports, .. } = &instance.kind {
                    let clock = ports
                        .iter()
                        .find(|port| matches!(port.kind, OpaqueExternPortKind::Clock))
                        .map(|port| port.name.as_str());
                    let order = ports
                        .iter()
                        .map(|port| port.name.as_str())
                        .collect::<Vec<_>>();
                    (clock, order)
                } else {
                    let child_name = instance
                        .referenced_block()
                        .expect("ordinary and behavioral instances reference package blocks");
                    let child = self.blocks[child_name];
                    let order = child
                        .ports
                        .iter()
                        .map(|port| match port {
                            BlockPort::Clock(name) => name.as_str(),
                            BlockPort::Input(node)
                            | BlockPort::Output(node)
                            | BlockPort::Inout(node) => child.port_name(*node),
                        })
                        .collect::<Vec<_>>();
                    (child.clock_port_name(), order)
                };
            if let Some(clock_name) = clock {
                let parent_clock = self
                    .block
                    .clock_port_name()
                    .expect("instantiation clocks were validated");
                connections.push((clock_name.to_string(), self.ports[parent_clock].to_expr()));
            }
            connections.sort_by_key(|(name, _)| {
                (
                    order
                        .iter()
                        .position(|port| *port == name)
                        .unwrap_or(usize::MAX),
                    name.clone(),
                )
            });
            for (name, expr) in &mut connections {
                if let Some(sv_type) = input_casts.get(name) {
                    for component in sv_type.split("::") {
                        validate_external_identifier(component, "input cast type")?;
                    }
                    let data_type = self.external_data_type(sv_type)?;
                    *expr = self.file.make_type_cast(&data_type, expr)?;
                }
            }
            let names = connections
                .iter()
                .map(|(name, _)| {
                    let name = if instance.kind == InstantiationKind::Block {
                        self.aliases.port(&instance.block, name)
                    } else {
                        name.as_str()
                    };
                    validate_external_identifier(name, "port")?;
                    Ok(name)
                })
                .collect::<Result<Vec<_>, BlockCodegenError>>()?;
            let expressions = connections
                .iter()
                .map(|(_, expr)| Some(expr))
                .collect::<Vec<_>>();
            let mut parameter_names = Vec::with_capacity(parameters.len());
            let mut parameter_expressions = Vec::with_capacity(parameters.len());
            for (name, value) in parameters {
                validate_external_identifier(name, "parameter")?;
                parameter_names.push(name.as_str());
                parameter_expressions.push(self.file.make_inline_verilog_expression(value));
            }
            let parameter_expression_refs = parameter_expressions.iter().collect::<Vec<_>>();
            let handle = self.file.make_instantiation(
                module_name,
                instance_name,
                &parameter_names,
                &parameter_expression_refs,
                &names,
                &expressions,
            )?;
            self.file.add_member_instantiation(self.module, handle)?;
        }
        Ok(())
    }

    /// Substitutes external-function placeholders into its public FFI template.
    fn emit_external_instantiation(
        &mut self,
        instance: &xlsynth_pir::ir::Instantiation,
        instance_name: &str,
        connections: &[(String, Expr)],
    ) -> Result<(), BlockCodegenError> {
        let foreign = self.package.get_fn(&instance.block).ok_or_else(|| {
            BlockCodegenError::InvalidBlock(format!(
                "external instance `{}` references missing function `{}`",
                instance.name, instance.block
            ))
        })?;
        let template = foreign
            .ffi_proto()
            .and_then(|ffi| ffi.code_template.as_deref())
            .ok_or_else(|| {
                BlockCodegenError::Unsupported(format!(
                    "external function `{}` has no ffi_proto code_template",
                    foreign.name
                ))
            })?;
        let template = std::str::from_utf8(template).map_err(|error| {
            BlockCodegenError::InvalidBlock(format!(
                "external function `{}` has a non-UTF-8 ffi_proto code_template at byte {}",
                foreign.name,
                error.valid_up_to()
            ))
        })?;
        let bindings = connections
            .iter()
            .map(|(name, value)| (name.as_str(), self.file.emit_expression(value)))
            .collect::<BTreeMap<_, _>>();
        let template = substitute_external_template(template, instance_name, &bindings)?;
        let statement = self.file.make_inline_verilog_statement(template.trim());
        self.file
            .add_member_inline_statement(self.module, statement);
        Ok(())
    }

    /// Builds the packed scalar or vector type used for one IR value.
    pub(crate) fn bits_type(&mut self, width: usize) -> Result<VastDataType, BlockCodegenError> {
        let width = i64::try_from(width).map_err(|_| {
            BlockCodegenError::Unsupported("bit-vector width exceeds i64".to_owned())
        })?;
        Ok(self.file.make_bit_vector_type(width, false)?)
    }

    /// Preserves outer array dimensions while packing tuple leaves into bits.
    pub(crate) fn value_type(&mut self, mut ty: &Type) -> Result<VastDataType, BlockCodegenError> {
        let mut dimensions = Vec::new();
        while let Type::Array(array) = ty {
            dimensions.push(i64::try_from(array.element_count).map_err(|_| {
                BlockCodegenError::Unsupported("array dimension exceeds i64".to_owned())
            })?);
            ty = &array.element_type;
        }
        let element = self.bits_type(ty.bit_count())?;
        if dimensions.is_empty() {
            Ok(element)
        } else {
            Ok(self.file.make_packed_array_type(element, &dimensions)?)
        }
    }

    /// Converts annotated inputs and electrical reads to their XLS types before
    /// use.
    fn bind_input_ports(&mut self) -> Result<(), BlockCodegenError> {
        let typed_inout_ports: HashSet<_> = self
            .block
            .inout_ports()
            .filter_map(|port| match &self.block.get_node(port).payload {
                NodePayload::ExtInoutPort {
                    name,
                    sv_type: Some(_),
                    ..
                } if self.options.emit_sv_types => self.ports.get(name).map(LogicRef::to_expr),
                _ => None,
            })
            .collect();
        for (index, node) in self.block.nodes.iter().enumerate() {
            let Some(value) = self.values[index] else {
                continue;
            };
            let normalize = match &node.payload {
                NodePayload::InputPort { sv_type, .. } => {
                    self.options.emit_sv_types && sv_type.is_some()
                }
                NodePayload::ExtInoutRead { .. } => {
                    typed_inout_ports.contains(&value.expr)
                        || matches!(node.ty, Type::Array(_)) && value.array_rank == 0
                }
                _ => false,
            };
            if normalize {
                let view = self.assign_node(NodeRef { index }, value.expr)?;
                self.values[index] = Some(view);
            }
        }
        Ok(())
    }

    /// Returns the represented expression for a node with nonzero bit width.
    pub(crate) fn required_value(&self, node: NodeRef) -> Result<Value, BlockCodegenError> {
        self.values[node.index].ok_or_else(|| {
            BlockCodegenError::InvalidBlock(format!(
                "node `{}` in block `{}` has no representable SystemVerilog value",
                self.block.get_node(node).name.clone().unwrap_or_else(|| {
                    format!(
                        "{}.{}",
                        self.block.get_node(node).payload.get_operator(),
                        self.block.get_node(node).text_id
                    )
                }),
                self.block.name
            ))
        })
    }

    /// Converts an arbitrary-width IR literal into its packed representation.
    pub(crate) fn literal(
        &mut self,
        value: &IrValue,
        ty: &Type,
    ) -> Result<Option<Expr>, BlockCodegenError> {
        if ty.bit_count() == 0 {
            return Ok(None);
        }
        match ty {
            Type::Bits(_) => {
                let formatted = value.to_string_fmt(IrFormatPreference::Hex);
                Ok(Some(
                    self.file.make_literal(&formatted, &LiteralFormat::Hex)?,
                ))
            }
            Type::Tuple(types) => {
                let values = value.as_elements()?;
                let mut expressions = Vec::new();
                for (value, ty) in values.iter().zip(types) {
                    if let Some(expression) = self.literal(value, ty)? {
                        expressions.push(expression);
                    }
                }
                Ok(self.concat_or_only(&expressions))
            }
            Type::Array(array) => {
                let values = value.as_elements()?;
                let mut expressions = Vec::new();
                for value in values.iter().rev() {
                    if let Some(expression) = self.literal(value, &array.element_type)? {
                        expressions.push(expression);
                    }
                }
                Ok(self.concat_or_only(&expressions))
            }
            Type::Token => Ok(None),
        }
    }

    /// Concatenates expressions while avoiding an unnecessary one-element
    /// brace.
    pub(crate) fn concat_or_only(&mut self, expressions: &[Expr]) -> Option<Expr> {
        match expressions {
            [] => None,
            [only] => Some(*only),
            many => {
                let refs = many.iter().collect::<Vec<_>>();
                Some(self.file.make_concat(&refs))
            }
        }
    }

    /// Allocates a deterministic module-local identifier without collisions.
    pub(crate) fn unique_name(&mut self, requested: &str) -> String {
        allocate_identifier(requested, |candidate| self.names.insert(candidate))
    }

    /// Declares a stable, indexable signal for one materialized IR node.
    pub(crate) fn declare_node(
        &mut self,
        node_ref: NodeRef,
    ) -> Result<LogicRef, BlockCodegenError> {
        let name = self.node_name(node_ref);
        let unique = self.unique_name(&name);
        let ty = self.value_type(self.block.get_node_ty(node_ref))?;
        let signal = self.file.add_logic(self.module, &unique, &ty)?;
        self.mark_emitted(node_ref);
        Ok(signal)
    }

    /// Builds the requested node name in the current source-layout scope.
    pub(crate) fn node_name(&self, node_ref: NodeRef) -> String {
        let node = self.block.get_node(node_ref);
        let original_name = node
            .name
            .clone()
            .unwrap_or_else(|| format!("{}_{}", node.payload.get_operator(), node.text_id));
        if let Some(stage) = self.current_stage {
            let base = strip_pipeline_prefix(&original_name);
            format!("p{stage}_{base}_comb")
        } else {
            original_name
        }
    }

    /// Emits a stable signal assignment and returns its indexable value.
    pub(crate) fn assign_node(
        &mut self,
        node_ref: NodeRef,
        expression: Expr,
    ) -> Result<Value, BlockCodegenError> {
        let signal = self.declare_node(node_ref)?;
        let assignment = self
            .file
            .make_continuous_assignment(&signal.to_expr(), &expression);
        self.file
            .add_member_continuous_assignment(self.module, assignment);
        Ok(Value::signal(signal).with_type(self.block.get_node_ty(node_ref)))
    }

    /// Returns whether this node should be assigned a dedicated named signal.
    pub(crate) fn should_assign(&self, node_ref: NodeRef, depth: usize) -> bool {
        self.must_assign(node_ref)
            || self.block.get_node(node_ref).name.is_some()
            || self.users[node_ref.index].len() > 1
            || depth > self.options.max_inline_depth
    }

    /// Preserves fixed-width and indexability boundaries required by lowering.
    fn must_assign(&self, node_ref: NodeRef) -> bool {
        let node = self.block.get_node(node_ref);
        matches!(node.ty, Type::Array(_))
            || matches!(
                node.payload,
                NodePayload::ArrayIndex { .. }
                    | NodePayload::ExtCarryOut { .. }
                    | NodePayload::ExtNaryAdd { .. }
            )
            || matches!(
                node.payload,
                NodePayload::Binop(
                    Binop::Add
                        | Binop::Sub
                        | Binop::Smul
                        | Binop::Umul
                        | Binop::Smulp
                        | Binop::Umulp
                        | Binop::Sdiv
                        | Binop::Udiv,
                    _,
                    _
                )
            )
            || self.options.separate_lines
            || self.users[node_ref.index]
                .iter()
                .any(|user| self.operand_must_be_named_reference(*user, node_ref))
    }

    /// A fixed update path needs no genvar comparisons or sized index wires.
    pub(crate) fn update_indices_are_constant(&self, indices: &[NodeRef]) -> bool {
        indices
            .iter()
            .all(|i| self.constant_update_indices.contains_key(i))
    }

    /// Identifies operand roles whose lowering requires a declared signal.
    fn operand_must_be_named_reference(&self, user: NodeRef, operand: NodeRef) -> bool {
        match &self.block.get_node(user).payload {
            NodePayload::RegisterWrite { .. } => true,
            NodePayload::BitSlice { arg, .. } => *arg == operand,
            NodePayload::TupleIndex { tuple, .. } => *tuple == operand,
            NodePayload::SignExt { arg, .. } => {
                *arg == operand && self.block.get_node_ty(operand).bit_count() > 1
            }
            NodePayload::ExtNaryAdd { terms, .. } => {
                terms.iter().any(|term| term.operand == operand)
            }
            NodePayload::OneHot { arg, .. }
            | NodePayload::Encode { arg }
            | NodePayload::ExtPrioEncode { arg, .. }
            | NodePayload::ExtClz { arg, .. }
            | NodePayload::ExtNormalizeLeft { arg, .. }
            | NodePayload::Unop(Unop::Reverse, arg) => {
                *arg == operand && self.block.get_node_ty(operand).bit_count() > 1
            }
            NodePayload::Sel {
                selector, cases, ..
            }
            | NodePayload::PrioritySel {
                selector, cases, ..
            }
            | NodePayload::OneHotSel { selector, cases } => *selector == operand && cases.len() > 1,
            NodePayload::ArraySlice {
                array,
                start,
                width,
            } => *width > 1 && (*array == operand || *start == operand),
            NodePayload::ArrayUpdate { indices, .. } => {
                // Genvar comparisons must not widen an inline index expression.
                indices.contains(&operand) && !self.update_indices_are_constant(indices)
            }
            _ => false,
        }
    }
}

/// Analyze all computed indices together, without propagating facts through
/// the (potentially quadratic in total size) chain of updated arrays.
fn constant_update_indices(block: &Block, indices: &[NodeRef]) -> HashMap<NodeRef, usize> {
    let mut constants = HashMap::new();
    let mut computed = Vec::new();
    for &index in indices {
        let node = block.get_node(index);
        match &node.payload {
            _ if node.ty == Type::Bits(0) => {
                constants.insert(index, 0);
            }
            NodePayload::Literal(IrValue::Bits(bits)) => {
                // An unrepresentable unsigned index is beyond every array.
                constants.insert(index, ir_bits_to_usize(bits).unwrap_or(usize::MAX));
            }
            NodePayload::InputPort { .. }
            | NodePayload::RegisterRead { .. }
            | NodePayload::InstantiationOutput { .. }
            | NodePayload::ExtInoutRead { .. } => {
                // Nonempty external values are dynamic.
            }
            _ => computed.push(index),
        }
    }
    if !computed.is_empty()
        && let Ok(facts) = analyze_scalar_cones(block, &computed)
    {
        for index in computed {
            if let Some(bits) = facts.bits(index).filter(|bits| bits.is_fully_known()) {
                constants.insert(index, ir_bits_to_usize(bits.value()).unwrap_or(usize::MAX));
            }
        }
    }
    constants
}

/// Substitutes named FFI expressions while unescaping doubled literal braces.
fn substitute_external_template(
    template: &str,
    instance_name: &str,
    bindings: &BTreeMap<&str, String>,
) -> Result<String, BlockCodegenError> {
    let bytes = template.as_bytes();
    let mut output = String::with_capacity(template.len());
    let mut index = 0usize;
    while index < bytes.len() {
        match bytes[index] {
            b'{' if bytes.get(index + 1) == Some(&b'{') => {
                output.push('{');
                index += 2;
            }
            b'}' if bytes.get(index + 1) == Some(&b'}') => {
                output.push('}');
                index += 2;
            }
            b'{' => {
                let start = index + 1;
                let mut nesting = 1usize;
                index = start;
                while index < bytes.len() && nesting != 0 {
                    match bytes[index] {
                        b'{' => nesting += 1,
                        b'}' => nesting -= 1,
                        _ => {
                            // Ordinary expression characters do not change
                            // brace nesting.
                        }
                    }
                    if nesting != 0 {
                        index += 1;
                    }
                }
                if index >= bytes.len() {
                    return Err(BlockCodegenError::InvalidBlock(format!(
                        "external instance `{instance_name}` has an unterminated \
                         ffi_proto placeholder"
                    )));
                }
                let name = &template[start..index];
                if name == "fn" {
                    output.push_str(instance_name);
                } else if let Some(value) = bindings.get(name) {
                    output.push_str(value);
                } else {
                    return Err(BlockCodegenError::InvalidBlock(format!(
                        "external instance `{instance_name}` leaves ffi_proto \
                         placeholder `{{{name}}}` unresolved"
                    )));
                }
                index += 1;
            }
            b'}' => {
                return Err(BlockCodegenError::InvalidBlock(format!(
                    "external instance `{instance_name}` has an unmatched \
                     closing brace in its ffi_proto template"
                )));
            }
            _ => {
                let character = template[index..]
                    .chars()
                    .next()
                    .expect("byte index is positioned at a UTF-8 character");
                output.push(character);
                index += character.len_utf8();
            }
        }
    }
    Ok(output)
}

/// Returns the first identifier of a simple or scope-qualified SV type name.
fn named_type_root(name: &str) -> Option<&str> {
    if is_inline_type(skip_sv_type_trivia(name)) {
        return None;
    }
    named_type_parts(name)?.first().copied()
}

/// Only explicit built-in type syntax can bypass named type validation.
fn is_inline_type(text: &str) -> bool {
    let (head, rest) = split_type_token(text);
    let rest = skip_sv_type_trivia(rest);
    match head {
        "enum" | "struct" | "union" => rest.contains('{') && rest.contains('}'),
        "logic" | "reg" | "bit" | "byte" | "shortint" | "int" | "longint" | "integer" | "time"
        | "real" | "shortreal" | "realtime" | "string" | "chandle" | "event" => {
            let rest = match split_type_token(rest) {
                ("signed" | "unsigned", tail) => skip_sv_type_trivia(tail),
                _ => rest,
            };
            rest.is_empty() || rest.starts_with('[')
        }
        _ => false,
    }
}

fn split_type_token(text: &str) -> (&str, &str) {
    let end = text
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '$')
        .unwrap_or(text.len());
    text.split_at(end)
}

/// Parses a scope-qualified SV type reference, allowing trivia between tokens.
fn named_type_parts(mut text: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    loop {
        let (identifier, rest) = split_type_token(skip_sv_type_trivia(text));
        if identifier.is_empty() {
            return None;
        }
        parts.push(identifier);
        text = skip_sv_type_trivia(rest);
        if text.is_empty() {
            return Some(parts);
        }
        text = text.strip_prefix("::")?;
    }
}

/// Recognizes an anonymous enum declaration at a port annotation boundary.
fn is_inline_enum_type(name: &str) -> bool {
    skip_sv_type_trivia(name)
        .strip_prefix("enum")
        .is_some_and(|rest| {
            rest.chars()
                .next()
                .is_some_and(|c| !c.is_ascii_alphanumeric() && c != '_' && c != '$')
        })
}

/// Skips whitespace and comments before the first token of an SV type.
fn skip_sv_type_trivia(mut text: &str) -> &str {
    loop {
        text = text.trim_start();
        if let Some(rest) = text.strip_prefix("/*") {
            if let Some((_, remaining)) = rest.split_once("*/") {
                text = remaining;
                continue;
            }
        } else if let Some(rest) = text.strip_prefix("//") {
            if let Some((_, remaining)) = rest.split_once('\n') {
                text = remaining;
                continue;
            }
        }
        return text;
    }
}

/// Rejects public interface names that SystemVerilog cannot represent safely.
pub(crate) fn validate_external_identifier(
    name: &str,
    kind: &str,
) -> Result<(), BlockCodegenError> {
    if !xlsynth_vast::is_system_verilog_simple_identifier(name) {
        return Err(BlockCodegenError::InvalidBlock(format!(
            "invalid SystemVerilog {kind} identifier `{name}`: identifier is reserved, \
             malformed, or requires escaping"
        )));
    }
    Ok(())
}

/// Reserves the first available legal spelling in the supplied namespace.
fn allocate_identifier(requested: &str, mut reserve: impl FnMut(String) -> bool) -> String {
    let mut base = sanitize_identifier(requested);
    if reserve(base.clone()) {
        return base;
    }
    let mut index = 1usize;
    loop {
        let candidate = format!("{base}__{index}");
        if reserve(candidate.clone()) {
            return candidate;
        }
        index += 1;
        if index == usize::MAX {
            base.push('_');
            index = 1;
        }
    }
}

/// Produces a valid, deterministic SystemVerilog identifier from an IR name.
fn sanitize_identifier(name: &str) -> String {
    let mut output = String::with_capacity(name.len() + 1);
    for (index, character) in name.chars().enumerate() {
        if character.is_ascii_alphabetic()
            || character == '_'
            || (index != 0 && (character.is_ascii_digit() || character == '$'))
        {
            output.push(character);
        } else {
            if index == 0 && character.is_ascii_digit() {
                output.push('_');
                output.push(character);
            } else {
                output.push('_');
            }
        }
    }
    if output.is_empty() {
        output.push('_');
    }
    if xlsynth_vast::is_system_verilog_keyword(&output) {
        output.push('_');
    }
    output
}

/// Removes an existing `p<digits>_` prefix before assigning a new stage.
fn strip_pipeline_prefix(name: &str) -> &str {
    let Some(rest) = name.strip_prefix('p') else {
        return name;
    };
    let digit_count = rest.chars().take_while(char::is_ascii_digit).count();
    if digit_count > 0 && rest[digit_count..].starts_with('_') {
        &rest[digit_count + 1..]
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn only_loops_reachable_from_the_selected_block_need_unrolling() {
        let source = r#"package reachable_loops

fn increment(x: bits[8] id=1) -> bits[8] {
  one: bits[8] = literal(value=1, id=2)
  ret result: bits[8] = add(x, one, id=3)
}
fn body(i: bits[2] id=4, carry: bits[8] id=5) -> bits[8] {
  ret next: bits[8] = invoke(carry, to_apply=increment, id=6)
}
fn fold(seed: bits[8] id=7) -> bits[8] {
  ret result: bits[8] = counted_for(seed, trip_count=3, stride=1, body=body, id=8)
}
fn delegate(seed: bits[8] id=9) -> bits[8] {
  ret result: bits[8] = invoke(seed, to_apply=fold, id=10)
}
block plain() {
  seed: bits[8] = literal(value=0, id=11)
  result: bits[8] = invoke(seed, to_apply=increment, id=12)
}
block loop_caller() {
  seed: bits[8] = literal(value=0, id=13)
  result: bits[8] = invoke(seed, to_apply=delegate, id=14)
}
block with_external_model() {
  instantiation external(block=loop_caller, kind=behavioral_extern_block)
  seed: bits[8] = literal(value=0, id=15)
  result: bits[8] = invoke(seed, to_apply=fold, id=16)
}
"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        for (top, expected) in [("plain", false), ("loop_caller", true)] {
            let blocks = blocks_in_dependency_order(&package, top).unwrap();
            assert_eq!(
                hierarchy_needs_unrolling(&package, blocks).unwrap(),
                expected,
                "{top}"
            );
        }
        let prepared = inline_invokes_for_codegen(package, Some("with_external_model")).unwrap();
        for (name, has_loop) in [("with_external_model", false), ("loop_caller", true)] {
            let block = prepared.get_block(name).unwrap();
            assert!(
                !block
                    .nodes
                    .iter()
                    .any(|n| matches!(n.payload, NodePayload::Invoke { .. }))
            );
            assert_eq!(
                block
                    .nodes
                    .iter()
                    .any(|n| matches!(n.payload, NodePayload::CountedFor { .. })),
                has_loop,
                "{name}"
            );
        }
    }
}
