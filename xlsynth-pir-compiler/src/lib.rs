// SPDX-License-Identifier: Apache-2.0

//! Lowers PIR functions and synchronous block logic to Cranelift IR for
//! native execution. JIT and ahead-of-time compilation share the lowering
//! and the storage layout used to pass values to generated code.

pub mod aot;
mod batch;
mod function_inlining;
mod internal_abi;
mod literals;
mod memo;
mod optimize;
/// The map proof generator samples bodies within the JIT's cost budget.
#[doc(hidden)]
pub use batch::is_batch_eligible as is_batch_candidate;
#[doc(hidden)]
pub use optimize::is_batch_candidate_after_simplification;
pub mod block;
pub mod expr;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::ptr;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, ExtFuncData, ExternalName, FuncRef, GlobalValue, GlobalValueData, InstBuilder,
    LibCall, MemFlags, Signature, Type as ClifType, Value, types,
};
use cranelift_codegen::isa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataId, FuncId, Linkage, Module, default_libcall_names};
use cranelift_object::{ObjectBuilder, ObjectModule};
use internal_abi::{EntryBuffers, InternalCallAbi};
use literals::LiteralPool;
use optimize::optimize_package_for_jit;
use target_lexicon::{OperatingSystem, Triple, Vendor};
use thiserror::Error;
use xlsynth_pir::ir::{self, Binop, NaryOp, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};
use xlsynth_pir::{IrBits, IrValue};
pub use xlsynth_pir_compiler_runtime::{
    AssertionFailure, AssumptionFailure, AssumptionFailureKind, CompiledEntrypoint,
    CompiledFunctionMetadata, CoverCount, EventKind, EventSiteMetadata, ExecutionContext,
    ExecutionOptions, ExecutionResult, RawExecutionContext, TraceMessage, TraceTupleFieldLayout,
    TraceValueLayout, WideBinaryOp, WideUnaryOp,
};
use xlsynth_pir_compiler_runtime::{
    native_ranges_overlap, xlsynth_pir_record_assert, xlsynth_pir_record_cover_predicate,
    xlsynth_pir_record_trace, xlsynth_pir_runtime_wide_binop, xlsynth_pir_runtime_wide_mulp,
};

/// Internal cycle functions receive an additional writable state pointer.
/// The ordinary function ABI, including exported AOT code, stays unchanged.
type CycleEntrypoint = unsafe extern "C" fn(
    *const *const u8,
    *mut u8,
    *mut u8,
    *mut RawExecutionContext,
    *mut u8,
) -> i32;

/// Finalized entrypoint with its corresponding calling convention.
enum NativeEntrypoint {
    Function(CompiledEntrypoint),
    Cycle(CycleEntrypoint),
}

/// Selects the order in which native code evaluates PIR nodes in the entry
/// function and its callees.
#[derive(Clone, Copy)]
enum NodeSchedule {
    /// Among nodes whose operands are ready, prefer those that free scalar
    /// temporaries to reduce register pressure.
    PressureAware,
    /// Follow [`xlsynth_pir::ir_eval::evaluation_order`] within each optimized
    /// body. Rewrites can renumber nodes and retained calls group events, so
    /// independent events can differ in order from the flat interpreter.
    Interpreter,
}

/// Describes the native scalar carrier used for one bits-typed PIR value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarLayout {
    /// Number of semantically meaningful PIR bits.
    pub bit_count: usize,
    /// Size of the native carrier in bytes.
    pub byte_count: usize,
}

impl ScalarLayout {
    fn from_type(ty: &Type) -> Result<Self, CompilerError> {
        let Type::Bits(bit_count) = ty else {
            return Err(CompilerError::UnsupportedType(ty.to_string()));
        };
        if *bit_count > 64 {
            return Err(CompilerError::UnsupportedType(format!(
                "bits[{bit_count}] is not a native scalar"
            )));
        }
        let byte_count = match bit_count {
            0 => 0,
            1..=8 => 1,
            9..=16 => 2,
            17..=32 => 4,
            33..=64 => 8,
            _ => unreachable!("bit width was validated above"),
        };
        Ok(Self {
            bit_count: *bit_count,
            byte_count,
        })
    }

    fn clif_type(self) -> ClifType {
        match self.byte_count {
            0 => types::I8,
            1 => types::I8,
            2 => types::I16,
            4 => types::I32,
            8 => types::I64,
            _ => unreachable!("scalar carrier size is fixed by construction"),
        }
    }

    fn storage_bit_count(self) -> usize {
        self.byte_count * 8
    }

    fn mask(self) -> u64 {
        if self.bit_count == 64 {
            u64::MAX
        } else {
            (1u64 << self.bit_count) - 1
        }
    }

    fn validate_value(self, value: u64) -> Result<(), CompilerError> {
        if value & !self.mask() != 0 {
            Err(CompilerError::InvalidArgument(format!(
                "value {value:#x} does not fit bits[{}]",
                self.bit_count
            )))
        } else {
            Ok(())
        }
    }
}

/// Describes the native limb storage used for a bitvector wider than 64 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideBitsLayout {
    /// Number of semantically meaningful PIR bits.
    pub bit_count: usize,
    /// Number of least-significant-first native `u64` limbs in storage.
    pub limb_count: usize,
}

// WideBitsLayout stores PIR bits in native u64 limbs, least significant
// first. Shifting a bit index right by LIMB_SHIFT gives its limb index.
const LIMB_BITS: usize = u64::BITS as usize;
const LIMB_SHIFT: u32 = LIMB_BITS.ilog2();

impl WideBitsLayout {
    fn new(bit_count: usize) -> Self {
        debug_assert!(bit_count > 64);
        Self {
            bit_count,
            limb_count: bit_count.div_ceil(64),
        }
    }

    fn byte_count(self) -> usize {
        self.limb_count * std::mem::size_of::<u64>()
    }

    fn high_mask(self) -> u64 {
        let remainder = self.bit_count % 64;
        if remainder == 0 {
            u64::MAX
        } else {
            (1u64 << remainder) - 1
        }
    }
}

/// Describes the native in-memory layout used for one supported PIR value.
///
/// Arrays use the same contiguous element layout as a Rust or C array whose
/// leaf type is the corresponding native scalar carrier. Tuples use C struct
/// field ordering, padding, and alignment, so callers may use corresponding
/// Rust structs annotated with `#[repr(C)]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeValueLayout {
    /// A bits value carried as a native integer type.
    Scalar(ScalarLayout),
    /// A bits value carried in least-significant-first `u64` limbs.
    WideBits(WideBitsLayout),
    /// A contiguous native array with recursively described elements.
    Array {
        /// Layout of one array element.
        element: Box<NativeValueLayout>,
        /// Number of array elements.
        element_count: usize,
    },
    /// A native C-compatible struct with recursively described fields.
    Tuple {
        /// Layout and byte offset of each field.
        fields: Vec<NativeTupleFieldLayout>,
        /// Size of the complete struct, including tail padding.
        byte_count: usize,
        /// Required alignment for the struct.
        alignment: usize,
    },
    /// A zero-sized token used only for event ordering.
    Token,
}

/// Describes one field in a native C-compatible PIR tuple layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeTupleFieldLayout {
    /// Native layout of the field value.
    pub layout: Box<NativeValueLayout>,
    /// Byte offset of the field from the containing tuple address.
    pub offset: usize,
}

impl NativeValueLayout {
    /// Constructs the native representation for a currently supported PIR type.
    pub fn from_type(ty: &Type) -> Result<Self, CompilerError> {
        match ty {
            Type::Bits(bit_count) if *bit_count <= 64 => {
                Ok(Self::Scalar(ScalarLayout::from_type(ty)?))
            }
            Type::Bits(bit_count) => Ok(Self::WideBits(WideBitsLayout::new(*bit_count))),
            Type::Array(array) => {
                if array.element_count == 0 {
                    return Err(CompilerError::UnsupportedType(
                        "zero-length native C arrays are unsupported".into(),
                    ));
                }
                let element = Self::from_type(array.element_type.as_ref())?;
                element
                    .byte_count()
                    .checked_mul(array.element_count)
                    .ok_or_else(|| {
                        CompilerError::UnsupportedType(format!(
                            "native layout size overflow for {ty}"
                        ))
                    })?;
                Ok(Self::Array {
                    element: Box::new(element),
                    element_count: array.element_count,
                })
            }
            Type::Tuple(field_types) => {
                let mut fields = Vec::with_capacity(field_types.len());
                let mut byte_count = 0usize;
                let mut alignment = 1usize;
                for field_ty in field_types {
                    let layout = Self::from_type(field_ty)?;
                    let offset = align_up(byte_count, layout.alignment())?;
                    byte_count = offset.checked_add(layout.byte_count()).ok_or_else(|| {
                        CompilerError::UnsupportedType(format!(
                            "native tuple layout size overflow for {ty}"
                        ))
                    })?;
                    alignment = alignment.max(layout.alignment());
                    fields.push(NativeTupleFieldLayout {
                        layout: Box::new(layout),
                        offset,
                    });
                }
                byte_count = align_up(byte_count, alignment)?;
                Ok(Self::Tuple {
                    fields,
                    byte_count,
                    alignment,
                })
            }
            Type::Token => Ok(Self::Token),
        }
    }

    /// Returns this layout's native size in bytes.
    pub fn byte_count(&self) -> usize {
        match self {
            Self::Scalar(layout) => layout.byte_count,
            Self::WideBits(layout) => layout.byte_count(),
            Self::Array {
                element,
                element_count,
            } => element.byte_count() * element_count,
            Self::Tuple { byte_count, .. } => *byte_count,
            Self::Token => 0,
        }
    }

    /// Returns this layout's native alignment in bytes.
    pub fn alignment(&self) -> usize {
        match self {
            Self::Scalar(layout) => layout.byte_count.max(1),
            Self::WideBits(_) => std::mem::align_of::<u64>(),
            Self::Array { element, .. } => element.alignment(),
            Self::Tuple { alignment, .. } => *alignment,
            Self::Token => 1,
        }
    }

    /// Returns the element stride for a native array layout.
    pub fn element_stride(&self) -> Option<usize> {
        match self {
            Self::Array { element, .. } => Some(element.byte_count()),
            Self::Scalar(_) | Self::WideBits(_) | Self::Tuple { .. } | Self::Token => None,
        }
    }

    /// Returns the scalar layout, if this layout represents bits directly.
    pub fn as_scalar(&self) -> Option<ScalarLayout> {
        match self {
            Self::Scalar(layout) => Some(*layout),
            Self::WideBits(_) | Self::Array { .. } | Self::Tuple { .. } | Self::Token => None,
        }
    }

    fn is_memory_backed(&self) -> bool {
        matches!(
            self,
            Self::WideBits(_) | Self::Array { .. } | Self::Tuple { .. }
        )
    }
}

/// Error produced while compiling or invoking a PIR function.
#[derive(Debug, Error)]
pub enum CompilerError {
    /// The PIR function is malformed for compilation.
    #[error("invalid PIR function: {0}")]
    InvalidFunction(String),
    /// A PIR type is outside the currently implemented type subset.
    #[error("unsupported PIR type: {0}")]
    UnsupportedType(String),
    /// A PIR operation is outside the currently implemented lowering subset.
    #[error("unsupported PIR node: {0}")]
    UnsupportedNode(String),
    /// Cranelift rejected or failed to finalize generated code.
    #[error("Cranelift backend error: {0}")]
    Backend(String),
    /// Invocation arguments do not conform to the native layout contract.
    #[error("invalid compiled-function argument: {0}")]
    InvalidArgument(String),
    /// A transitional dynamic value adapter operation failed.
    #[error("value conversion error: {0}")]
    Value(String),
    /// Generated code returned a non-success status.
    #[error("compiled execution returned status {0}")]
    ExecutionFailed(i32),
}

impl CompilerError {
    /// Returns whether compilation rejected an as-yet unsupported PIR
    /// construct.
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::UnsupportedType(_) | Self::UnsupportedNode(_))
    }
}

/// Executable native code for one supported PIR function.
///
/// Bits values through width 64 use native integer carrier storage sized to
/// the next one of `u8`, `u16`, `u32`, or `u64`; `bits[0]` occupies zero
/// bytes. Wider bits values use least-significant-first native `u64` limbs.
/// Arrays of supported values use native contiguous array storage; tuples use
/// `#[repr(C)]`-compatible struct storage.
pub struct PirFunctionCompiler {
    batched_sites: usize,
    memoized_sites: usize,
    _code: JitCode,
    entrypoint: NativeEntrypoint,
    param_layouts: Vec<NativeValueLayout>,
    result_layout: NativeValueLayout,
    metadata: CompiledFunctionMetadata,
    scratch_byte_count: usize,
    scratch_alignment: usize,
}

/// Value and observable events produced by one dynamic-value execution.
#[derive(Debug, Clone, PartialEq)]
pub struct IrExecutionResult {
    pub value: IrValue,
    pub events: ExecutionResult,
}

/// A native compilation unit. A function has one return value. A block has
/// independent stores that can run as soon as their operands are available.
#[derive(Clone, Copy)]
enum Body<'a> {
    Function(&'a ir::Fn),
    Block(&'a block::LoweredBlock),
}

impl std::ops::Deref for Body<'_> {
    type Target = ir::NodeGraph;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Function(f) => &f.graph,
            Self::Block(c) => &c.graph.graph,
        }
    }
}

impl<'a> Body<'a> {
    fn as_function(self) -> Option<&'a ir::Fn> {
        match self {
            Self::Function(f) => Some(f),
            Self::Block(_) => None,
        }
    }

    fn has_state(self) -> bool {
        matches!(self, Self::Block(c) if c.stateful)
    }

    fn return_node(self) -> Option<NodeRef> {
        self.as_function().and_then(|f| f.ret_node_ref)
    }

    /// Keep the declared result order even when a producer feeds several ports.
    fn roots(self) -> impl Iterator<Item = NodeRef> + 'a {
        let fields: &[NodeRef] = match self {
            Self::Function(_) => &[],
            Self::Block(c) => &c.graph.results,
        };
        let next: &[NodeRef] = match self {
            Self::Block(c) => &c.next,
            Self::Function(_) => &[],
        };
        self.return_node()
            .into_iter()
            .chain(fields.iter().chain(next).copied())
    }

    fn has_destination(self, n: NodeRef) -> bool {
        match self {
            Self::Function(f) => f.ret_node_ref == Some(n),
            Self::Block(c) => c.stores.contains_key(&n),
        }
    }

    fn params(self) -> &'a [NodeRef] {
        match self {
            Self::Function(f) => &f.params,
            Self::Block(c) => &c.graph.params,
        }
    }

    fn param_layouts(self) -> Result<Vec<NativeValueLayout>, CompilerError> {
        if let Self::Block(c) = self {
            return Ok(c.param_layouts.clone());
        }
        self.params()
            .iter()
            .map(|&n| NativeValueLayout::from_type(self.get_node_ty(n)))
            .collect()
    }

    fn result_layout(self) -> Result<NativeValueLayout, CompilerError> {
        match self {
            Self::Function(f) => NativeValueLayout::from_type(&f.ret_ty),
            Self::Block(c) => Ok(c.result_layout.clone()),
        }
    }
}

/// Per-function lowering work prepared before native code emission.
struct PlannedFunction<'a> {
    function: Body<'a>,
    param_layouts: Vec<NativeValueLayout>,
    result_layout: NativeValueLayout,
    order: Vec<NodeRef>,
    scratch_plan: ScratchPlan,
    event_sites: HashMap<NodeRef, u32>,
    internal_abi: Option<InternalCallAbi>,
    /// Only retained block calls with instance-specific events take an index.
    takes_event_base: bool,
}

/// Package-reachable lowering work shared by JIT and AOT compilation.
struct PlannedFunctions<'a> {
    function_names: Vec<String>,
    plans: HashMap<String, PlannedFunction<'a>>,
    metadata: CompiledFunctionMetadata,
    scratch_byte_count: usize,
    scratch_alignment: usize,
}

/// Relocatable native object code and calling-contract metadata for one PIR
/// function.
#[derive(Debug, Clone)]
pub struct AotArtifact {
    /// Relocatable object bytes containing the exported compiled entrypoint.
    pub object_code: Vec<u8>,
    /// Exported symbol naming the compiled entrypoint in `object_code`.
    pub entrypoint_symbol: String,
    /// Native parameter layouts accepted by the entrypoint.
    pub param_layouts: Vec<NativeValueLayout>,
    /// Native result layout written by the entrypoint.
    pub result_layout: NativeValueLayout,
    /// Static event-site metadata consumed by the execution context.
    pub metadata: CompiledFunctionMetadata,
    /// Bytes required for caller-owned temporary storage.
    pub scratch_byte_count: usize,
    /// Alignment required for caller-owned temporary storage.
    pub scratch_alignment: usize,
}

/// Calling-contract metadata for one exported AOT entrypoint.
#[derive(Debug, Clone)]
pub struct AotEntrypointArtifact {
    /// Exported symbol naming the compiled entrypoint.
    pub entrypoint_symbol: String,
    /// Native parameter layouts accepted by the entrypoint.
    pub param_layouts: Vec<NativeValueLayout>,
    /// Native result layout written by the entrypoint.
    pub result_layout: NativeValueLayout,
    /// Static event-site metadata consumed by the execution context.
    pub metadata: CompiledFunctionMetadata,
    /// Bytes required for caller-owned temporary storage.
    pub scratch_byte_count: usize,
    /// Alignment required for caller-owned temporary storage.
    pub scratch_alignment: usize,
}

impl From<&AotArtifact> for AotEntrypointArtifact {
    fn from(artifact: &AotArtifact) -> Self {
        Self {
            entrypoint_symbol: artifact.entrypoint_symbol.clone(),
            param_layouts: artifact.param_layouts.clone(),
            result_layout: artifact.result_layout.clone(),
            metadata: artifact.metadata.clone(),
            scratch_byte_count: artifact.scratch_byte_count,
            scratch_alignment: artifact.scratch_alignment,
        }
    }
}

/// One exported function to compile into an AOT package object.
pub struct AotPackageEntrypoint<'a> {
    pub package: &'a ir::Package,
    pub function_name: &'a str,
    pub entrypoint_symbol: &'a str,
}

/// Relocatable native object code and per-entrypoint metadata for an AOT
/// package.
#[derive(Debug, Clone)]
pub struct AotPackageArtifact {
    /// Relocatable object bytes containing all exported compiled entrypoints.
    pub object_code: Vec<u8>,
    /// Calling-contract metadata for each exported entrypoint, in input order.
    pub entrypoints: Vec<AotEntrypointArtifact>,
}

/// Checks the layout and typing required by each standalone lowering entry
/// point.
fn verify_standalone_function(function: &ir::Fn) -> Result<(), CompilerError> {
    function
        .check_pir_layout_invariants()
        .map_err(CompilerError::InvalidFunction)?;
    xlsynth_pir::ir_verify::verify_function(function)
        .map_err(|e| CompilerError::InvalidFunction(e.to_string()))
}

impl PirFunctionCompiler {
    /// Compiles the reachable portion of a PIR function into native host code.
    pub fn compile(function: &ir::Fn) -> Result<Self, CompilerError> {
        verify_standalone_function(function)?;
        Self::compile_functions(None, function, NodeSchedule::PressureAware)
    }

    /// Compiles a package's selected top function and its referenced callees.
    pub fn compile_package(package: &ir::Package) -> Result<Self, CompilerError> {
        let top = package.get_top_fn().ok_or_else(|| {
            CompilerError::InvalidFunction("package has no top-level function".into())
        })?;
        Self::compile_package_function(package, &top.name)
    }

    /// Compiles the named package function and its referenced callees.
    pub fn compile_package_function(
        package: &ir::Package,
        function_name: &str,
    ) -> Result<Self, CompilerError> {
        xlsynth_pir::ir_verify::verify_package(package)
            .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
        let function = package.get_fn(function_name).ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "package has no function named '{function_name}'"
            ))
        })?;
        Self::compile_functions(Some(package), function, NodeSchedule::PressureAware)
    }

    /// Declares runtime symbols and reachable functions for host JIT lowering.
    fn jit_module(
        planned: &PlannedFunctions<'_>,
        top: Body<'_>,
        schedule: NodeSchedule,
    ) -> Result<(JITModule, BTreeMap<String, FuncId>), CompilerError> {
        let flags = match schedule {
            NodeSchedule::Interpreter => &[("opt_level", "speed")][..],
            NodeSchedule::PressureAware => &[],
        };
        let mut builder = jit_builder(flags)?;
        builder.symbol(
            "xlsynth_pir_record_assert",
            xlsynth_pir_record_assert as *const u8,
        );
        builder.symbol(
            "xlsynth_pir_record_cover_predicate",
            xlsynth_pir_record_cover_predicate as *const u8,
        );
        builder.symbol(
            "xlsynth_pir_record_trace",
            xlsynth_pir_record_trace as *const u8,
        );
        builder.symbol(
            "xlsynth_pir_runtime_wide_binop",
            xlsynth_pir_runtime_wide_binop as *const u8,
        );
        builder.symbol(
            "xlsynth_pir_runtime_wide_mulp",
            xlsynth_pir_runtime_wide_mulp as *const u8,
        );
        let mut module = JITModule::new(builder);
        let mut function_ids = BTreeMap::new();
        for (index, function_name) in planned.function_names.iter().enumerate() {
            let is_top = function_name == &top.name;
            let symbol = if is_top {
                "xlsynth_pir_entry".to_string()
            } else {
                format!("xlsynth_pir_fn_{index}")
            };
            let signature = compiled_function_signature(&module, &planned.plans[function_name]);
            let function_id = module
                .declare_function(
                    &symbol,
                    if is_top {
                        Linkage::Export
                    } else {
                        Linkage::Local
                    },
                    &signature,
                )
                .map_err(|error| CompilerError::Backend(error.to_string()))?;
            function_ids.insert(function_name.clone(), function_id);
        }
        Ok((module, function_ids))
    }

    fn compile_functions(
        package: Option<&ir::Package>,
        top: &ir::Fn,
        schedule: NodeSchedule,
    ) -> Result<Self, CompilerError> {
        let prepared = optimize_package_for_jit(package, top)?;
        let top = prepared.get_top_fn().expect("prepared entry");
        Self::compile_body(Some(&prepared), Body::Function(top), schedule)
    }

    /// Share machine-code generation across PIR functions and direct block
    /// graphs.
    fn compile_body(
        package: Option<&ir::Package>,
        top: Body<'_>,
        schedule: NodeSchedule,
    ) -> Result<Self, CompilerError> {
        let mut planned = plan_reachable_functions(package, top, schedule)?;
        let (module, function_ids) = Self::jit_module(&planned, top, schedule)?;
        let mut code = JitCode(Some(module));
        let module = code.0.as_mut().unwrap();
        let batches = batch::Kernels::new(module, &planned, None)?;
        // A block continuation owns zeroed storage across ticks. Public
        // function entrypoints accept arbitrary caller-supplied scratch.
        let memoized_sites = if batch::SUPPORTED && matches!(schedule, NodeSchedule::Interpreter) {
            memo::plan(&mut planned, &top.name, &batches)
        } else {
            0
        };
        let top_plan = &planned.plans[&top.name];
        let mut literals = LiteralPool::default();
        define_planned_functions(module, &planned, &function_ids, &batches, &mut literals)?;
        literals.define(module)?;
        module
            .finalize_definitions()
            .map_err(|error| CompilerError::Backend(error.to_string()))?;

        let function_id = function_ids[&top.name];
        let entrypoint_ptr = module.get_finalized_function(function_id);
        // SAFETY: jit_module uses the same condition to select the exact
        // four- or five-pointer C signature for this finalized symbol.
        let entrypoint = if top.has_state() {
            NativeEntrypoint::Cycle(unsafe {
                std::mem::transmute::<*const u8, CycleEntrypoint>(entrypoint_ptr)
            })
        } else {
            NativeEntrypoint::Function(unsafe {
                std::mem::transmute::<*const u8, CompiledEntrypoint>(entrypoint_ptr)
            })
        };
        Ok(Self {
            batched_sites: batches.sites,
            memoized_sites,
            _code: code,
            entrypoint,
            param_layouts: top_plan.param_layouts.clone(),
            result_layout: top_plan.result_layout.clone(),
            metadata: planned.metadata,
            scratch_byte_count: planned.scratch_byte_count,
            scratch_alignment: planned.scratch_alignment,
        })
    }

    /// Returns the native layouts for function parameters.
    pub fn param_layouts(&self) -> &[NativeValueLayout] {
        &self.param_layouts
    }

    /// Returns the native layout for the function result.
    pub fn result_layout(&self) -> &NativeValueLayout {
        &self.result_layout
    }

    /// Returns static metadata for observable event sites in this function.
    pub fn metadata(&self) -> &CompiledFunctionMetadata {
        &self.metadata
    }

    /// Returns the required size of the aggregate-intermediate scratch slab.
    pub fn scratch_byte_count(&self) -> usize {
        self.scratch_byte_count
    }

    /// Returns the required alignment of the aggregate-intermediate scratch
    /// slab.
    pub fn scratch_alignment(&self) -> usize {
        self.scratch_alignment
    }

    /// Runs generated code directly against caller-owned native storage.
    ///
    /// No parameter or result values are copied by this method. The generated
    /// code reads from the provided input pointers and writes the result at
    /// `output`. This convenience entrypoint allocates its scratch slab for
    /// each call; use [`Self::run_native_with_scratch`] to reuse scratch
    /// storage across repeated executions.
    ///
    /// # Safety
    ///
    /// Nonempty inputs must be non-null, aligned and readable for their
    /// [`NativeValueLayout`]. A nonempty `output` must be non-null, aligned
    /// and writable for the result layout. Values must obey their bits-width
    /// invariants.
    ///
    /// Generated code requires the full limb range of a wide bits result
    /// to be disjoint from every input. The `run_native` methods check this
    /// and return [`CompilerError::InvalidArgument`] on overlap before calling
    /// the generated code. An aggregate identity copy permits identical
    /// input and output storage, but not partial overlap.
    pub unsafe fn run_native(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
    ) -> Result<(), CompilerError> {
        let mut context = ExecutionContext::new(&self.metadata);
        // SAFETY: this method forwards the caller's storage contract and owns
        // an active execution context for the duration of generated execution.
        unsafe { self.run_native_with_context(inputs, output, &mut context) }
    }

    /// Runs generated code with a caller-owned observable-event collector.
    ///
    /// # Safety
    ///
    /// Input and output pointer requirements match [`Self::run_native`].
    pub unsafe fn run_native_with_context(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
        context: &mut ExecutionContext<'_>,
    ) -> Result<(), CompilerError> {
        debug_assert!(self.scratch_alignment <= std::mem::align_of::<u64>());
        let mut scratch_words =
            vec![0u64; self.scratch_byte_count.div_ceil(std::mem::size_of::<u64>())];
        let scratch = if scratch_words.is_empty() {
            ptr::null_mut()
        } else {
            scratch_words.as_mut_ptr().cast::<u8>()
        };
        // SAFETY: the caller upholds the native argument/result contract; the
        // scratch vector is aligned and remains alive for this call.
        unsafe {
            self.run_native_with_scratch_and_context(
                inputs,
                output,
                scratch,
                scratch_words.len() * std::mem::size_of::<u64>(),
                context,
            )
        }
    }

    /// Runs generated code using caller-owned inputs, result, and scratch
    /// storage.
    ///
    /// This is the allocation-free execution entrypoint for repeated calls.
    /// A nonempty scratch buffer must have at least
    /// [`Self::scratch_byte_count`] bytes and satisfy
    /// [`Self::scratch_alignment`].
    ///
    /// # Safety
    ///
    /// The input and output requirements are the same as for
    /// [`Self::run_native`]. When scratch storage is required, `scratch` must
    /// be non-null, properly aligned, writable for `scratch_byte_count` bytes,
    /// and remain alive for this call. Scratch must be disjoint from the
    /// inputs and output.
    pub unsafe fn run_native_with_scratch(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
        scratch: *mut u8,
        scratch_byte_count: usize,
    ) -> Result<(), CompilerError> {
        let mut context = ExecutionContext::new(&self.metadata);
        // SAFETY: this method forwards the caller's native-storage contract
        // while owning an active context for the generated call.
        unsafe {
            self.run_native_with_scratch_and_context(
                inputs,
                output,
                scratch,
                scratch_byte_count,
                &mut context,
            )
        }
    }

    /// Runs generated code with caller-owned storage and an event collector.
    ///
    /// # Safety
    ///
    /// Input, output, and scratch pointer requirements match
    /// [`Self::run_native_with_scratch`].
    pub unsafe fn run_native_with_scratch_and_context(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
        scratch: *mut u8,
        scratch_byte_count: usize,
        context: &mut ExecutionContext<'_>,
    ) -> Result<(), CompilerError> {
        // SAFETY: this public entrypoint only accepts ordinary functions.
        unsafe { self.run_native_entry(inputs, output, scratch, scratch_byte_count, context, None) }
    }

    /// The caller additionally supplies a disjoint, writable next buffer of
    /// the last parameter's layout for a stateful cycle.
    unsafe fn run_native_entry(
        &self,
        inputs: &[*const u8],
        output: *mut u8,
        scratch: *mut u8,
        scratch_byte_count: usize,
        context: &mut ExecutionContext<'_>,
        next: Option<*mut u8>,
    ) -> Result<(), CompilerError> {
        if inputs.len() != self.param_layouts.len() {
            return Err(CompilerError::InvalidArgument(format!(
                "expected {} input pointers, got {}",
                self.param_layouts.len(),
                inputs.len()
            )));
        }
        if inputs
            .iter()
            .zip(&self.param_layouts)
            .any(|(pointer, layout)| layout.byte_count() != 0 && pointer.is_null())
            || (self.result_layout.byte_count() != 0 && output.is_null())
        {
            return Err(CompilerError::InvalidArgument(
                "nonempty native input/output pointers must be non-null".to_string(),
            ));
        }
        // A wide result can overwrite an input limb before a later output
        // limb reads it. For example, an update at bit 64 consumes update[0]
        // only after writing output[0].
        if let NativeValueLayout::WideBits(wide) = &self.result_layout {
            for (i, (&input, layout)) in inputs.iter().zip(&self.param_layouts).enumerate() {
                if native_ranges_overlap(output, wide.byte_count(), input, layout.byte_count()) {
                    return Err(CompilerError::InvalidArgument(format!(
                        "wide result overlaps input {i}"
                    )));
                }
            }
        }
        if scratch_byte_count < self.scratch_byte_count {
            return Err(CompilerError::InvalidArgument(format!(
                "scratch buffer has {scratch_byte_count} bytes, requires {}",
                self.scratch_byte_count
            )));
        }
        if self.scratch_byte_count != 0
            && (scratch.is_null() || (scratch as usize) % self.scratch_alignment != 0)
        {
            return Err(CompilerError::InvalidArgument(format!(
                "scratch buffer must be non-null and aligned to {} bytes",
                self.scratch_alignment
            )));
        }
        // SAFETY: the caller upholds the pointer and layout contract stated
        // above; the function was finalized with this exact ABI.
        let mut raw_context = context.raw_context();
        let status = match (&self.entrypoint, next) {
            (NativeEntrypoint::Function(entry), None) => unsafe {
                entry(inputs.as_ptr(), output, scratch, &mut raw_context)
            },
            (NativeEntrypoint::Cycle(entry), Some(next)) => unsafe {
                entry(inputs.as_ptr(), output, scratch, &mut raw_context, next)
            },
            _ => {
                return Err(CompilerError::InvalidArgument(
                    "wrong cycle destination".into(),
                ));
            }
        };
        if status == 0 {
            Ok(())
        } else {
            Err(CompilerError::ExecutionFailed(status))
        }
    }

    /// Runs scalar compiled code through a convenient integer adapter.
    pub fn run_u64(&self, args: &[u64]) -> Result<u64, CompilerError> {
        if args.len() != self.param_layouts.len() {
            return Err(CompilerError::InvalidArgument(format!(
                "expected {} arguments, got {}",
                self.param_layouts.len(),
                args.len()
            )));
        }
        let param_layouts = self
            .param_layouts
            .iter()
            .map(require_scalar_layout)
            .collect::<Result<Vec<_>, _>>()?;
        let result_layout = require_scalar_layout(&self.result_layout)?;
        let inputs = args
            .iter()
            .zip(&param_layouts)
            .map(|(value, layout)| NativeScalar::new(*layout, *value))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = inputs.iter().map(NativeScalar::as_ptr).collect::<Vec<_>>();
        let mut output = NativeScalar::new(result_layout, 0)?;
        // SAFETY: `NativeScalar` allocates the native carrier selected by its
        // layout and remains alive for the generated call.
        unsafe { self.run_native(&pointers, output.as_mut_ptr())? };
        Ok(output.value() & result_layout.mask())
    }

    /// Transitional dynamic-value adapter used by differential tests and
    /// fuzzing.
    pub fn run_ir_values(&self, args: &[IrValue]) -> Result<IrValue, CompilerError> {
        Ok(self
            .run_ir_values_with_events(args, ExecutionOptions::default())?
            .value)
    }

    /// Runs dynamic PIR values and returns the value plus observable events.
    pub fn run_ir_values_with_events(
        &self,
        args: &[IrValue],
        options: ExecutionOptions,
    ) -> Result<IrExecutionResult, CompilerError> {
        if args.len() != self.param_layouts.len() {
            return Err(CompilerError::InvalidArgument(format!(
                "expected {} arguments, got {}",
                self.param_layouts.len(),
                args.len()
            )));
        }
        let mut context = ExecutionContext::new_with_options(&self.metadata, options);
        let inputs = args
            .iter()
            .zip(&self.param_layouts)
            .map(|(arg, layout)| NativeValueStorage::from_ir_value(layout, arg))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = inputs
            .iter()
            .map(NativeValueStorage::as_ptr)
            .collect::<Vec<_>>();
        let mut output = NativeValueStorage::zeroed(&self.result_layout);
        // SAFETY: each `NativeValueStorage` owns aligned storage with exactly
        // the corresponding published native layout and lives across the call.
        unsafe { self.run_native_with_context(&pointers, output.as_mut_ptr(), &mut context)? };
        Ok(IrExecutionResult {
            value: output.to_ir_value(&self.result_layout)?,
            events: context.result(),
        })
    }
}

/// Keep JIT, captured CLIF and both object emitters on the same ABI.
fn compiled_function_signature<M: Module>(module: &M, plan: &PlannedFunction<'_>) -> Signature {
    let pointer = module.target_config().pointer_type();
    let mut signature = module.make_signature();
    if let Some(abi) = &plan.internal_abi {
        return abi.signature(plan, signature, pointer);
    }
    // Inputs, output, scratch, execution context, optional next state
    // and an optional final index for calls to retained blocks.
    let count = if plan.function.has_state() { 5 } else { 4 };
    signature.params.resize(count, AbiParam::new(pointer));
    if plan.takes_event_base {
        signature.params.push(AbiParam::new(types::I32));
    }
    signature.returns.push(AbiParam::new(types::I32));
    signature
}

/// PIR functions and data have different placement guarantees in JIT and object
/// code.
trait PirModule: Module {
    fn declare_pir_callee(
        &mut self,
        id: FuncId,
        function: &mut cranelift_codegen::ir::Function,
    ) -> FuncRef {
        self.declare_func_in_func(id, function)
    }

    fn declare_pir_literal(
        &self,
        id: DataId,
        function: &mut cranelift_codegen::ir::Function,
    ) -> GlobalValue {
        self.declare_data_in_func(id, function)
    }
}

impl PirModule for ObjectModule {}

impl PirModule for JITModule {
    fn declare_pir_callee(
        &mut self,
        id: FuncId,
        function: &mut cranelift_codegen::ir::Function,
    ) -> FuncRef {
        let target = self.declare_func_in_func(id, function);
        // Cranelift infers colocation from local linkage, but separate JIT
        // allocations can exceed the ±2 GiB range of an x86-64 relative call.
        function.dfg.ext_funcs[target].colocated = false;
        target
    }

    fn declare_pir_literal(
        &self,
        id: DataId,
        function: &mut cranelift_codegen::ir::Function,
    ) -> GlobalValue {
        let global = self.declare_data_in_func(id, function);
        // JIT code and read-only data also live in separate allocations.
        let GlobalValueData::Symbol { colocated, .. } = &mut function.global_values[global] else {
            unreachable!("module data must be a symbol")
        };
        *colocated = false;
        global
    }
}

fn declare_function_targets<M: PirModule>(
    module: &mut M,
    function: &mut cranelift_codegen::ir::Function,
    function_ids: &BTreeMap<String, FuncId>,
) -> HashMap<String, FuncRef> {
    function_ids
        .iter()
        .map(|(name, id)| (name.clone(), module.declare_pir_callee(*id, function)))
        .collect()
}

fn resolve_function<'a>(
    package: Option<&'a ir::Package>,
    top: Body<'a>,
    function_name: &str,
) -> Result<Body<'a>, CompilerError> {
    if function_name == top.name {
        return Ok(top);
    }
    if let Body::Block(block) = top
        && let Some(child) = block.children.get(function_name)
    {
        return Ok(Body::Block(child));
    }
    package
        .and_then(|package| package.get_fn(function_name))
        .map(Body::Function)
        .ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "function '{}' references unknown function '{function_name}'",
                top.name
            ))
        })
}

/// Callee-first lowering order and bodies required by map or loop drivers.
#[derive(Default)]
struct CallGraph {
    postorder: Vec<String>,
    checked_targets: HashSet<String>,
}

/// Returns callees before callers for the top-reachable function graph.
fn reachable_call_graph(
    package: Option<&ir::Package>,
    top: Body<'_>,
) -> Result<CallGraph, CompilerError> {
    fn visit(
        package: Option<&ir::Package>,
        top: Body<'_>,
        function_name: &str,
        active: &mut HashSet<String>,
        visited: &mut HashSet<String>,
        graph: &mut CallGraph,
    ) -> Result<(), CompilerError> {
        if visited.contains(function_name) {
            return Ok(());
        }
        if !active.insert(function_name.to_string()) {
            return Err(CompilerError::InvalidFunction(format!(
                "recursive function graph through function '{function_name}' is not valid XLS IR"
            )));
        }
        let function = resolve_function(package, top, function_name)?;
        for node in &function.nodes {
            let callee = match &node.payload {
                NodePayload::Invoke { to_apply, .. } => to_apply,
                NodePayload::Map {
                    to_apply: target, ..
                }
                | NodePayload::CountedFor { body: target, .. } => {
                    // These drivers build pointer tables. A body has one
                    // signature even when an ordinary invoke also targets the
                    // same body.
                    graph.checked_targets.insert(target.clone());
                    target
                }
                _ => continue,
            };
            visit(package, top, callee, active, visited, graph)?;
        }
        active.remove(function_name);
        visited.insert(function_name.to_string());
        graph.postorder.push(function_name.to_string());
        Ok(())
    }

    let mut graph = CallGraph::default();
    visit(
        package,
        top,
        &top.name,
        &mut HashSet::new(),
        &mut HashSet::new(),
        &mut graph,
    )?;
    Ok(graph)
}

fn plan_reachable_functions<'a>(
    package: Option<&'a ir::Package>,
    top: Body<'a>,
    schedule: NodeSchedule,
) -> Result<PlannedFunctions<'a>, CompilerError> {
    let CallGraph {
        postorder: function_names,
        checked_targets,
    } = reachable_call_graph(package, top)?;
    let mut scratch_byte_count = 0usize;
    let mut scratch_alignment = 1usize;
    let mut plans = HashMap::new();
    let mut metadata = CompiledFunctionMetadata::default();
    let mut block_sites = HashMap::new();
    for function_name in &function_names {
        let function = resolve_function(package, top, function_name)?;
        let param_layouts = function.param_layouts()?;
        let result_layout = function.result_layout()?;
        let order = reachable_scheduled_order(function, schedule)?;
        for node_ref in &order {
            NativeValueLayout::from_type(&function.get_node(*node_ref).ty)?;
        }
        let mut scratch_plan = ScratchPlan::for_function(function, &order, &plans)?;
        scratch_byte_count = align_up(scratch_byte_count, scratch_plan.alignment)?;
        let scratch_base = scratch_byte_count;
        scratch_byte_count = scratch_byte_count
            .checked_add(scratch_plan.byte_count)
            .ok_or_else(|| {
                CompilerError::UnsupportedType("package scratch size overflow".into())
            })?;
        scratch_alignment = scratch_alignment.max(scratch_plan.alignment);
        scratch_plan.rebase_offsets(scratch_base)?;
        let event_sites = append_event_metadata(function, &order, &mut metadata, &mut block_sites)?;
        let takes_event_base = function_name != &top.name
            && matches!(function, Body::Block(b) if !b.events.offsets.is_empty());
        let mut plan = PlannedFunction {
            function,
            param_layouts,
            result_layout,
            order,
            scratch_plan,
            event_sites,
            internal_abi: None,
            takes_event_base,
        };
        if function_name != &top.name && !checked_targets.contains(function_name) {
            plan.internal_abi = InternalCallAbi::plan(&plan, &plans);
        }
        plans.insert(function_name.clone(), plan);
    }
    // Function sites have absolute IDs shared across all calls. Block slots
    // follow them, with one copy of the metadata per elaborated instance.
    if let Body::Block(root) = top {
        metadata
            .event_sites
            .len()
            .checked_add(root.events.sites.len())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| CompilerError::UnsupportedType("too many event sites".into()))?;
        for event in root.events.sites.iter() {
            let mut site = block_sites
                .get(&event.node_id)
                .ok_or_else(|| {
                    CompilerError::InvalidFunction(format!("missing block event {}", event.node_id))
                })?
                .clone();
            site.node_text_id = event.result_id;
            if site.kind == EventKind::Assert
                && !event.prefix.is_empty()
                && let Some(label) = site.label.as_mut()
            {
                *label = format!("{}.{}", event.prefix, label);
            }
            metadata.event_sites.push(site);
        }
    }
    Ok(PlannedFunctions {
        function_names,
        plans,
        metadata,
        scratch_byte_count,
        scratch_alignment,
    })
}

/// Captures a standalone function through the host JIT lowering path.
pub fn lower_to_clif(function: &ir::Fn) -> Result<PackageClif, CompilerError> {
    verify_standalone_function(function)?;
    capture_clif(None, function)
}

/// Finalized, unoptimized host CLIF for a package's top function and callees.
#[derive(Debug)]
pub struct PackageClif {
    /// Module function ID of the selected top.
    pub entry: u32,
    /// Generated bodies keyed by the index of their namespace-zero external
    /// name. Imported runtime functions have no body here.
    pub functions: BTreeMap<u32, cranelift_codegen::ir::Function>,
    /// Read-only native images keyed by the index of their namespace-one
    /// symbol.
    pub literal_data: BTreeMap<u32, Box<[u8]>>,
    /// Size in bytes of the scratch buffer passed to the top function.
    pub scratch_bytes: usize,
    /// Process address of the trusted 64-lane pack/call/unpack routine, if
    /// present.
    pub batch_run: Option<u64>,
}

impl PackageClif {
    /// Returns the top body from this capture.
    pub fn entry_function(&self) -> &cranelift_codegen::ir::Function {
        &self.functions[&self.entry]
    }
}

/// Captures the CLIF produced by package JIT lowering without executing it.
pub fn lower_package_to_clif(package: &ir::Package) -> Result<PackageClif, CompilerError> {
    xlsynth_pir::ir_verify::verify_package(package)
        .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
    let top = package.get_top_fn().ok_or_else(|| {
        CompilerError::InvalidFunction("package has no top-level function".into())
    })?;
    capture_clif(Some(package), top)
}

/// Uses the JIT's declarations, scratch plan and lowering for every body.
fn capture_clif(package: Option<&ir::Package>, top: &ir::Fn) -> Result<PackageClif, CompilerError> {
    let prepared = optimize_package_for_jit(package, top)?;
    let top = prepared.get_top_fn().expect("prepared entry");
    capture_prepared_clif(Some(&prepared), top)
}

/// Capture exactly the supplied call graph, including any retained callees.
fn capture_prepared_clif(
    package: Option<&ir::Package>,
    top: &ir::Fn,
) -> Result<PackageClif, CompilerError> {
    let schedule = NodeSchedule::PressureAware;
    let top = Body::Function(top);
    let planned = plan_reachable_functions(package, top, schedule)?;
    let (mut module, ids) = PirFunctionCompiler::jit_module(&planned, top, schedule)?;
    let mut functions = BTreeMap::new();
    let batches = batch::Kernels::new(&mut module, &planned, Some(&mut functions))?;
    let mut literals = LiteralPool::default();
    for name in &planned.function_names {
        let context =
            lower_planned_function(&mut module, &planned, name, &ids, &batches, &mut literals)?;
        functions.insert(ids[name].as_u32(), context.func);
    }
    Ok(PackageClif {
        entry: ids[&top.name].as_u32(),
        literal_data: literals.into_data(),
        functions,
        scratch_bytes: planned.scratch_byte_count,
        batch_run: batch::SUPPORTED.then_some(batch::run as *const () as u64),
    })
}

/// Compiles one PIR function into a relocatable native object for the host
/// target.
///
/// The emitted function uses [`CompiledEntrypoint`] and imports helper symbols
/// exported by `xlsynth-pir-compiler-runtime` when runtime-backed operations or
/// observable events are present.
pub fn compile_aot(
    function: &ir::Fn,
    entrypoint_symbol: &str,
) -> Result<AotArtifact, CompilerError> {
    verify_standalone_function(function)?;
    compile_reachable_aot(None, function, entrypoint_symbol)
}

/// Compiles a package function and its reachable callees into a relocatable
/// native object for the host target.
pub fn compile_package_aot(
    package: &ir::Package,
    function_name: &str,
    entrypoint_symbol: &str,
) -> Result<AotArtifact, CompilerError> {
    xlsynth_pir::ir_verify::verify_package(package)
        .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
    let function = package.get_fn(function_name).ok_or_else(|| {
        CompilerError::InvalidFunction(format!("package has no function named '{function_name}'"))
    })?;
    compile_reachable_aot(Some(package), function, entrypoint_symbol)
}

/// Compiles multiple package entrypoints into one relocatable native object for
/// the host target.
pub fn compile_aot_package(
    object_name: &str,
    entrypoints: &[AotPackageEntrypoint<'_>],
) -> Result<AotPackageArtifact, CompilerError> {
    if object_name.is_empty() {
        return Err(CompilerError::InvalidArgument(
            "AOT package object name must not be empty".into(),
        ));
    }
    if entrypoints.is_empty() {
        return Err(CompilerError::InvalidArgument(
            "AOT package must contain at least one entrypoint".into(),
        ));
    }

    let mut entrypoint_symbols = HashSet::new();
    let mut planned_entrypoints = Vec::with_capacity(entrypoints.len());
    for entrypoint in entrypoints {
        if entrypoint.entrypoint_symbol.is_empty() {
            return Err(CompilerError::InvalidArgument(
                "AOT entrypoint symbol must not be empty".into(),
            ));
        }
        if !entrypoint_symbols.insert(entrypoint.entrypoint_symbol.to_string()) {
            return Err(CompilerError::InvalidArgument(format!(
                "AOT package contains duplicate entrypoint symbol `{}`",
                entrypoint.entrypoint_symbol
            )));
        }
        xlsynth_pir::ir_verify::verify_package(entrypoint.package)
            .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
        let function = entrypoint
            .package
            .get_fn(entrypoint.function_name)
            .ok_or_else(|| {
                CompilerError::InvalidFunction(format!(
                    "package has no function named '{}'",
                    entrypoint.function_name
                ))
            })?;
        planned_entrypoints.push(PlannedAotEntrypoint {
            top_name: function.name.clone(),
            entrypoint_symbol: entrypoint.entrypoint_symbol.to_string(),
            planned: plan_reachable_functions(
                Some(entrypoint.package),
                Body::Function(function),
                NodeSchedule::PressureAware,
            )?,
        });
    }

    let mut module = host_object_module(object_name)?;

    let mut all_function_ids = Vec::with_capacity(planned_entrypoints.len());
    for planned_entrypoint in &planned_entrypoints {
        let mut function_ids = BTreeMap::new();
        for (index, function_name) in planned_entrypoint.planned.function_names.iter().enumerate() {
            let is_top = function_name == &planned_entrypoint.top_name;
            let symbol = if is_top {
                planned_entrypoint.entrypoint_symbol.clone()
            } else {
                format!(
                    "{}__xlsynth_pir_fn_{index}",
                    planned_entrypoint.entrypoint_symbol
                )
            };
            let signature = compiled_function_signature(
                &module,
                &planned_entrypoint.planned.plans[function_name],
            );
            let function_id = module
                .declare_function(
                    &symbol,
                    if is_top {
                        Linkage::Export
                    } else {
                        Linkage::Local
                    },
                    &signature,
                )
                .map_err(|error| CompilerError::Backend(error.to_string()))?;
            function_ids.insert(function_name.clone(), function_id);
        }
        all_function_ids.push(function_ids);
    }

    let mut literals = LiteralPool::default();
    for (planned_entrypoint, function_ids) in planned_entrypoints.iter().zip(&all_function_ids) {
        define_planned_functions(
            &mut module,
            &planned_entrypoint.planned,
            function_ids,
            &batch::Kernels::default(),
            &mut literals,
        )?;
    }
    literals.define(&mut module)?;

    let object_code = module
        .finish()
        .emit()
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    let entrypoints = planned_entrypoints
        .into_iter()
        .map(|planned_entrypoint| {
            let top_plan = planned_entrypoint
                .planned
                .plans
                .get(&planned_entrypoint.top_name)
                .ok_or_else(|| {
                    CompilerError::InvalidFunction(format!(
                        "missing compilation plan for '{}'",
                        planned_entrypoint.top_name
                    ))
                })?;
            Ok(AotEntrypointArtifact {
                entrypoint_symbol: planned_entrypoint.entrypoint_symbol,
                param_layouts: top_plan.param_layouts.clone(),
                result_layout: top_plan.result_layout.clone(),
                metadata: planned_entrypoint.planned.metadata,
                scratch_byte_count: planned_entrypoint.planned.scratch_byte_count,
                scratch_alignment: planned_entrypoint.planned.scratch_alignment,
            })
        })
        .collect::<Result<Vec<_>, CompilerError>>()?;
    Ok(AotPackageArtifact {
        object_code,
        entrypoints,
    })
}

struct PlannedAotEntrypoint<'a> {
    top_name: String,
    entrypoint_symbol: String,
    planned: PlannedFunctions<'a>,
}

/// Builds the typed function consumed by JIT and AOT code generation.
fn lower_planned_function<M: PirModule>(
    module: &mut M,
    planned: &PlannedFunctions<'_>,
    function_name: &str,
    function_ids: &BTreeMap<String, FuncId>,
    batches: &batch::Kernels,
    literals: &mut LiteralPool,
) -> Result<cranelift_codegen::Context, CompilerError> {
    let plan = &planned.plans[function_name];
    let mut context = module.make_context();
    let pointer_type = module.target_config().pointer_type();
    let declaration = module
        .declarations()
        .get_function_decl(function_ids[function_name]);
    context.func.signature = declaration.signature.clone();
    let runtime_callbacks = declare_runtime_callbacks(module, &mut context.func, pointer_type)?;
    let function_targets = declare_function_targets(module, &mut context.func, function_ids);
    let maps = batches.declare(module, &mut context.func, plan, &planned.plans);
    let mut function_builder_context = FunctionBuilderContext::new();
    {
        let mut function_builder =
            FunctionBuilder::new(&mut context.func, &mut function_builder_context);
        lower_function(
            plan,
            planned,
            &function_targets,
            &maps,
            runtime_callbacks,
            module,
            literals,
            &mut function_builder,
        )?;
        function_builder.finalize();
    }
    Ok(context)
}

/// Submits the finalized functions to Cranelift for code generation.
fn define_planned_functions<M: PirModule>(
    module: &mut M,
    planned: &PlannedFunctions<'_>,
    function_ids: &BTreeMap<String, FuncId>,
    batches: &batch::Kernels,
    literals: &mut LiteralPool,
) -> Result<(), CompilerError> {
    for name in &planned.function_names {
        let mut context =
            lower_planned_function(module, planned, name, function_ids, batches, literals)?;
        module
            .define_function(function_ids[name], &mut context)
            .map_err(|error| CompilerError::Backend(error.to_string()))?;
        module.clear_context(&mut context);
    }
    Ok(())
}

fn compile_reachable_aot(
    package: Option<&ir::Package>,
    top: &ir::Fn,
    entrypoint_symbol: &str,
) -> Result<AotArtifact, CompilerError> {
    if entrypoint_symbol.is_empty() {
        return Err(CompilerError::InvalidArgument(
            "AOT entrypoint symbol must not be empty".into(),
        ));
    }
    let planned =
        plan_reachable_functions(package, Body::Function(top), NodeSchedule::PressureAware)?;
    let top_plan = planned.plans.get(&top.name).ok_or_else(|| {
        CompilerError::InvalidFunction(format!("missing compilation plan for '{}'", top.name))
    })?;
    let mut module = host_object_module(entrypoint_symbol)?;

    let mut function_ids = BTreeMap::new();
    for (index, function_name) in planned.function_names.iter().enumerate() {
        let is_top = function_name == &top.name;
        let symbol = if is_top {
            entrypoint_symbol.to_string()
        } else {
            format!("{entrypoint_symbol}__xlsynth_pir_fn_{index}")
        };
        let signature = compiled_function_signature(&module, &planned.plans[function_name]);
        let function_id = module
            .declare_function(
                &symbol,
                if is_top {
                    Linkage::Export
                } else {
                    Linkage::Local
                },
                &signature,
            )
            .map_err(|error| CompilerError::Backend(error.to_string()))?;
        function_ids.insert(function_name.clone(), function_id);
    }

    let mut literals = LiteralPool::default();
    define_planned_functions(
        &mut module,
        &planned,
        &function_ids,
        &batch::Kernels::default(),
        &mut literals,
    )?;
    literals.define(&mut module)?;
    let object_code = module
        .finish()
        .emit()
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    Ok(AotArtifact {
        object_code,
        entrypoint_symbol: entrypoint_symbol.to_string(),
        param_layouts: top_plan.param_layouts.clone(),
        result_layout: top_plan.result_layout.clone(),
        metadata: planned.metadata,
        scratch_byte_count: planned.scratch_byte_count,
        scratch_alignment: planned.scratch_alignment,
    })
}

/// Creates a host module with the AOT calling convention and codegen settings.
fn host_object_module(object_name: &str) -> Result<ObjectModule, CompilerError> {
    let isa_builder = host_aot_isa_builder()?;
    let mut flags_builder = settings::builder();
    flags_builder
        .enable("is_pic")
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    flags_builder
        .set("opt_level", "speed")
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flags_builder))
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    let object_builder = ObjectBuilder::new(isa, object_name, default_libcall_names())
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    Ok(ObjectModule::new(object_builder))
}

fn host_aot_isa_builder() -> Result<isa::Builder, CompilerError> {
    let mut isa_builder = isa::lookup(normalized_host_aot_triple())
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    cranelift_native::infer_native_flags(&mut isa_builder)
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    Ok(isa_builder)
}

fn normalized_host_aot_triple() -> Triple {
    normalize_host_aot_triple(Triple::host())
}

fn normalize_host_aot_triple(mut triple: Triple) -> Triple {
    if triple.vendor == Vendor::Apple
        && matches!(triple.operating_system, OperatingSystem::Darwin(_))
    {
        // `target-lexicon` reports macOS hosts as `*-apple-darwin`.
        // Cranelift's object backend emits Mach-O PLATFORM_UNKNOWN for Darwin,
        // which Apple ld rejects, so use the concrete macOS platform instead.
        triple.operating_system = OperatingSystem::MacOSX(None);
    }
    triple
}

/// Configure the native JIT and platform library calls shared by all frontends.
fn jit_builder(flags: &[(&str, &str)]) -> Result<JITBuilder, CompilerError> {
    JITBuilder::with_flags(flags, default_libcall_names())
        .map_err(|error| CompilerError::Backend(error.to_string()))
}

/// Owns executable code and its read-only literal data for the lifetime of
/// every entrypoint and block continuation.
struct JitCode(Option<JITModule>);

impl Drop for JitCode {
    fn drop(&mut self) {
        let Some(module) = self.0.take() else {
            return;
        };
        // SAFETY: all entrypoints are private and borrow the code owner,
        // so dropping this owner cannot overlap an invocation of its code.
        unsafe { module.free_memory() };
    }
}

fn require_scalar_layout(layout: &NativeValueLayout) -> Result<ScalarLayout, CompilerError> {
    layout.as_scalar().ok_or_else(|| {
        CompilerError::UnsupportedType("this operation requires a native scalar value".into())
    })
}

enum NativeScalar {
    Zero,
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
}

/// Aligned native storage for typed calls and reusable block instances.
struct NativeValueStorage {
    words: Vec<u64>,
}

impl NativeValueStorage {
    fn zeroed(layout: &NativeValueLayout) -> Self {
        Self {
            words: vec![0; layout.byte_count().div_ceil(std::mem::size_of::<u64>())],
        }
    }

    fn from_ir_value(layout: &NativeValueLayout, value: &IrValue) -> Result<Self, CompilerError> {
        if NativeValueLayout::from_type(&value.type_())? != *layout {
            return Err(CompilerError::InvalidArgument(format!(
                "value type {} does not match native layout {layout:?}",
                value.type_()
            )));
        }
        let mut storage = Self::zeroed(layout);
        // SAFETY: storage is sized from `layout` and aligned to at least all
        // currently supported scalar and aggregate layouts.
        unsafe { write_ir_value_to_native(storage.as_mut_ptr(), layout, value)? };
        Ok(storage)
    }

    fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast()
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.words.as_mut_ptr().cast()
    }

    fn to_ir_value(&self, layout: &NativeValueLayout) -> Result<IrValue, CompilerError> {
        // SAFETY: storage remains live and was allocated for `layout`.
        unsafe { read_ir_value_from_native(self.as_ptr(), layout) }
    }
}

unsafe fn write_ir_value_to_native(
    destination: *mut u8,
    layout: &NativeValueLayout,
    value: &IrValue,
) -> Result<(), CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let bits = value
                .as_bits()
                .map_err(|error| CompilerError::Value(error.to_string()))?;
            if bits.get_bit_count() != scalar.bit_count {
                return Err(CompilerError::InvalidArgument(format!(
                    "expected bits[{}] argument, got bits[{}]",
                    scalar.bit_count,
                    bits.get_bit_count()
                )));
            }
            if scalar.bit_count == 0 {
                return Ok(());
            }
            let integer = bits
                .to_u64()
                .map_err(|error| CompilerError::Value(error.to_string()))?;
            let bytes = integer.to_ne_bytes();
            // SAFETY: the caller provides storage for this scalar layout.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), destination, scalar.byte_count);
            }
        }
        NativeValueLayout::WideBits(wide) => {
            let bits = value
                .as_bits()
                .map_err(|error| CompilerError::Value(error.to_string()))?;
            if bits.get_bit_count() != wide.bit_count {
                return Err(CompilerError::InvalidArgument(format!(
                    "expected bits[{}] argument, got bits[{}]",
                    wide.bit_count,
                    bits.get_bit_count()
                )));
            }
            // SAFETY: storage is sized and aligned for these canonical limbs
            // and is separate from the borrowed native value's storage.
            unsafe {
                ptr::copy_nonoverlapping(
                    bits.limbs().as_ptr(),
                    destination.cast::<u64>(),
                    wide.limb_count,
                );
            }
        }
        NativeValueLayout::Array {
            element,
            element_count,
        } => {
            let elements = value
                .as_elements()
                .map_err(|error| CompilerError::InvalidArgument(error.to_string()))?;
            if elements.len() != *element_count {
                return Err(CompilerError::InvalidArgument(format!(
                    "expected array with {element_count} elements, got {}",
                    elements.len()
                )));
            }
            for (index, child) in elements.iter().enumerate() {
                // SAFETY: each child lies in its recursively described region.
                unsafe {
                    write_ir_value_to_native(
                        destination.wrapping_add(index * element.byte_count()),
                        element,
                        child,
                    )?;
                }
            }
        }
        NativeValueLayout::Tuple { fields, .. } => {
            let elements = value
                .as_elements()
                .map_err(|error| CompilerError::InvalidArgument(error.to_string()))?;
            if elements.len() != fields.len() {
                return Err(CompilerError::InvalidArgument(format!(
                    "expected tuple with {} fields, got {}",
                    fields.len(),
                    elements.len()
                )));
            }
            for (field, child) in fields.iter().zip(elements.iter()) {
                // SAFETY: each field lies at its published C-compatible offset.
                unsafe {
                    write_ir_value_to_native(
                        destination.wrapping_add(field.offset),
                        field.layout.as_ref(),
                        child,
                    )?;
                }
            }
        }
        NativeValueLayout::Token => {
            // A token has no native bytes to write or inspect.
        }
    }
    Ok(())
}

unsafe fn read_ir_value_from_native(
    source: *const u8,
    layout: &NativeValueLayout,
) -> Result<IrValue, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            if scalar.bit_count == 0 {
                return IrValue::make_ubits(0, 0)
                    .map_err(|error| CompilerError::Value(error.to_string()));
            }
            let mut bytes = [0u8; std::mem::size_of::<u64>()];
            // SAFETY: the caller provides readable storage for this scalar
            // layout.
            unsafe {
                ptr::copy_nonoverlapping(source, bytes.as_mut_ptr(), scalar.byte_count);
            }
            IrValue::make_ubits(scalar.bit_count, u64::from_ne_bytes(bytes) & scalar.mask())
                .map_err(|error| CompilerError::Value(error.to_string()))
        }
        NativeValueLayout::WideBits(wide) => {
            let mut bytes = Vec::with_capacity(wide.limb_count * std::mem::size_of::<u64>());
            for limb_index in 0..wide.limb_count {
                // SAFETY: storage is sized and aligned for the described limbs.
                let limb = unsafe {
                    source
                        .add(limb_index * std::mem::size_of::<u64>())
                        .cast::<u64>()
                        .read()
                };
                bytes.extend_from_slice(&limb.to_le_bytes());
            }
            bytes.truncate(wide.bit_count.div_ceil(8));
            let high_remainder = wide.bit_count % 8;
            if high_remainder != 0 {
                let mask = (1u8 << high_remainder) - 1;
                *bytes.last_mut().expect("wide bits has bytes") &= mask;
            }
            IrBits::from_le_bytes(wide.bit_count, &bytes)
                .map(|bits| IrValue::from_bits(&bits))
                .map_err(|error| CompilerError::Value(error.to_string()))
        }
        NativeValueLayout::Array {
            element,
            element_count,
        } => {
            let mut elements = Vec::with_capacity(*element_count);
            for index in 0..*element_count {
                // SAFETY: each child lies in its recursively described region.
                elements.push(unsafe {
                    read_ir_value_from_native(
                        source.wrapping_add(index * element.byte_count()),
                        element,
                    )?
                });
            }
            IrValue::make_array(&elements).map_err(|error| CompilerError::Value(error.to_string()))
        }
        NativeValueLayout::Tuple { fields, .. } => {
            let mut elements = Vec::with_capacity(fields.len());
            for field in fields {
                // SAFETY: each field lies at its published C-compatible offset.
                elements.push(unsafe {
                    read_ir_value_from_native(
                        source.wrapping_add(field.offset),
                        field.layout.as_ref(),
                    )?
                });
            }
            Ok(IrValue::make_tuple(&elements))
        }
        NativeValueLayout::Token => Ok(IrValue::make_token()),
    }
}

impl NativeScalar {
    fn new(layout: ScalarLayout, value: u64) -> Result<Self, CompilerError> {
        layout.validate_value(value)?;
        Ok(match layout.byte_count {
            0 => Self::Zero,
            1 => Self::U8(value as u8),
            2 => Self::U16(value as u16),
            4 => Self::U32(value as u32),
            8 => Self::U64(value),
            _ => unreachable!("scalar carrier size is fixed by construction"),
        })
    }

    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Zero => ptr::null(),
            Self::U8(value) => ptr::from_ref(value).cast(),
            Self::U16(value) => ptr::from_ref(value).cast(),
            Self::U32(value) => ptr::from_ref(value).cast(),
            Self::U64(value) => ptr::from_ref(value).cast(),
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Zero => ptr::null_mut(),
            Self::U8(value) => ptr::from_mut(value).cast(),
            Self::U16(value) => ptr::from_mut(value).cast(),
            Self::U32(value) => ptr::from_mut(value).cast(),
            Self::U64(value) => ptr::from_mut(value).cast(),
        }
    }

    fn value(&self) -> u64 {
        match self {
            Self::Zero => 0,
            Self::U8(value) => u64::from(*value),
            Self::U16(value) => u64::from(*value),
            Self::U32(value) => u64::from(*value),
            Self::U64(value) => *value,
        }
    }
}

#[derive(Debug)]
struct ScratchPlan {
    offsets: HashMap<NodeRef, usize>,
    in_place_array_updates: HashSet<NodeRef>,
    gate_zero_offset: Option<usize>,
    gate_zero_byte_count: usize,
    call_sites: HashMap<NodeRef, CallScratchPlan>,
    counted_for_sites: HashMap<NodeRef, CountedForScratchPlan>,
    trace_sites: HashMap<NodeRef, TraceScratchPlan>,
    runtime_scalar_offsets: HashMap<NodeRef, usize>,
    runtime_temporary_offsets: [Option<usize>; 2],
    byte_count: usize,
    alignment: usize,
}

/// Scratch for the argument pointers and result storage of an invoke or map.
#[derive(Debug, Default)]
struct CallScratchPlan {
    memo_offset: Option<usize>,
    pointer_array_offset: Option<usize>,
    scalar_operand_offsets: Vec<Option<usize>>,
    output_offset: Option<usize>,
}

#[derive(Debug)]
struct CountedForScratchPlan {
    pointer_array_offset: usize,
    induction_offset: Option<usize>,
    carry_offset: Option<usize>,
    scalar_operand_offsets: Vec<Option<usize>>,
    output_offset: Option<usize>,
}

#[derive(Debug)]
struct TraceScratchPlan {
    pointer_array_offset: usize,
    scalar_operand_offsets: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Copy)]
struct ScratchSlot {
    offset: usize,
    byte_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct ActiveScratchSlot {
    slot: ScratchSlot,
    last_use: usize,
}

/// Identifies the storage an address-valued node can return at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackingStorageOrigin {
    MaterializedScratch(NodeRef),
    NonReusable(NodeRef),
    SharedGateZero,
}

impl ScratchPlan {
    /// Assigns reusable native scratch slots for materialized intermediates.
    fn for_function(
        body: Body<'_>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
    ) -> Result<Self, CompilerError> {
        let function = &*body;
        let (offsets, in_place_array_updates, mut byte_count, mut alignment) =
            assign_materialized_scratch_offsets(body, order)?;
        let (gate_zero_offset, gate_zero_byte_count) =
            reserve_gate_zero_storage(function, order, &mut byte_count, &mut alignment)?;
        let mut call_sites = HashMap::new();
        let mut counted_for_sites = HashMap::new();
        let mut trace_sites = HashMap::new();
        let mut runtime_scalar_offsets = HashMap::new();
        let mut runtime_temporary_offsets = [None; 2];
        for node_ref in order {
            let NodePayload::Trace { operands, .. } = &function.get_node(*node_ref).payload else {
                continue;
            };
            let mut scalar_operand_offsets = Vec::with_capacity(operands.len());
            for operand in operands {
                let layout = NativeValueLayout::from_type(&function.get_node(*operand).ty)?;
                if matches!(layout, NativeValueLayout::Scalar(_)) {
                    byte_count = align_up(byte_count, layout.alignment())?;
                    scalar_operand_offsets.push(Some(byte_count));
                    byte_count = byte_count.checked_add(layout.byte_count()).ok_or_else(|| {
                        CompilerError::UnsupportedType("trace scratch size overflow".into())
                    })?;
                    alignment = alignment.max(layout.alignment());
                } else {
                    scalar_operand_offsets.push(None);
                }
            }
            let pointer_alignment = std::mem::align_of::<*const u8>();
            byte_count = align_up(byte_count, pointer_alignment)?;
            let pointer_array_offset = byte_count;
            byte_count = byte_count
                .checked_add(operands.len() * std::mem::size_of::<*const u8>())
                .ok_or_else(|| {
                    CompilerError::UnsupportedType("trace pointer size overflow".into())
                })?;
            alignment = alignment.max(pointer_alignment);
            trace_sites.insert(
                *node_ref,
                TraceScratchPlan {
                    pointer_array_offset,
                    scalar_operand_offsets,
                },
            );
        }
        if function_uses_runtime_bits_callback(function, order)? {
            for node_ref in order {
                let NativeValueLayout::Scalar(_) =
                    NativeValueLayout::from_type(&function.get_node(*node_ref).ty)?
                else {
                    continue;
                };
                byte_count = align_up(byte_count, std::mem::align_of::<u64>())?;
                runtime_scalar_offsets.insert(*node_ref, byte_count);
                byte_count = byte_count
                    .checked_add(std::mem::size_of::<u64>())
                    .ok_or_else(|| {
                        CompilerError::UnsupportedType("runtime scratch size overflow".into())
                    })?;
                alignment = alignment.max(std::mem::align_of::<u64>());
            }
            for offset in &mut runtime_temporary_offsets {
                byte_count = align_up(byte_count, std::mem::align_of::<u64>())?;
                *offset = Some(byte_count);
                byte_count = byte_count
                    .checked_add(std::mem::size_of::<u64>())
                    .ok_or_else(|| {
                        CompilerError::UnsupportedType("runtime temporary size overflow".into())
                    })?;
                alignment = alignment.max(std::mem::align_of::<u64>());
            }
        }
        for node_ref in order {
            let operands = match &function.get_node(*node_ref).payload {
                NodePayload::Invoke { operands, to_apply } => {
                    if let Some(abi) = &callees[to_apply].internal_abi {
                        if abi.returns.is_some() {
                            // Direct arguments and results occupy no call-site
                            // scratch.
                            continue;
                        }
                        // Only the result needs storage for this call.
                        &[][..]
                    } else {
                        operands.as_slice()
                    }
                }
                NodePayload::Map { array, .. } => std::slice::from_ref(array),
                _ => continue,
            };
            let mut scalar_operand_offsets = Vec::with_capacity(operands.len());
            for operand in operands {
                let layout = NativeValueLayout::from_type(&function.get_node(*operand).ty)?;
                let offset =
                    if matches!(layout, NativeValueLayout::Scalar(_)) && layout.byte_count() != 0 {
                        Some(reserve_scratch_region(
                            &mut byte_count,
                            &mut alignment,
                            layout.byte_count(),
                            layout.alignment(),
                            "invoke scalar argument scratch size overflow",
                        )?)
                    } else {
                        None
                    };
                scalar_operand_offsets.push(offset);
            }
            let pointer_array_offset = if operands.is_empty() {
                None
            } else {
                let pointer_array_byte_count = operands
                    .len()
                    .checked_mul(std::mem::size_of::<*const u8>())
                    .ok_or_else(|| {
                        CompilerError::UnsupportedType(
                            "call argument pointer storage size overflow".into(),
                        )
                    })?;
                Some(reserve_scratch_region(
                    &mut byte_count,
                    &mut alignment,
                    pointer_array_byte_count,
                    std::mem::align_of::<*const u8>(),
                    "call argument pointer storage size overflow",
                )?)
            };
            let result_layout = NativeValueLayout::from_type(&function.get_node(*node_ref).ty)?;
            let output_offset = if result_layout.byte_count() == 0 {
                None
            } else {
                Some(reserve_scratch_region(
                    &mut byte_count,
                    &mut alignment,
                    result_layout.byte_count(),
                    result_layout.alignment(),
                    "call result storage size overflow",
                )?)
            };
            call_sites.insert(
                *node_ref,
                CallScratchPlan {
                    memo_offset: None,
                    pointer_array_offset,
                    scalar_operand_offsets,
                    output_offset,
                },
            );
        }
        for node_ref in order {
            let NodePayload::CountedFor {
                body,
                invariant_args,
                ..
            } = &function.get_node(*node_ref).payload
            else {
                continue;
            };
            let induction_layout = callees[body].param_layouts.first().ok_or_else(|| {
                CompilerError::InvalidFunction(format!(
                    "counted_for body '{body}' has no induction parameter"
                ))
            })?;
            let induction_offset = if induction_layout.byte_count() == 0 {
                None
            } else {
                Some(reserve_scratch_region(
                    &mut byte_count,
                    &mut alignment,
                    induction_layout.byte_count(),
                    induction_layout.alignment(),
                    "counted_for induction scratch size overflow",
                )?)
            };
            let result_layout = NativeValueLayout::from_type(&function.get_node(*node_ref).ty)?;
            let carry_offset = if result_layout.byte_count() == 0 {
                None
            } else {
                Some(reserve_scratch_region(
                    &mut byte_count,
                    &mut alignment,
                    result_layout.byte_count(),
                    result_layout.alignment(),
                    "counted_for carry scratch size overflow",
                )?)
            };
            let mut scalar_operand_offsets = Vec::with_capacity(invariant_args.len());
            for operand in invariant_args {
                let layout = NativeValueLayout::from_type(&function.get_node(*operand).ty)?;
                let offset =
                    if matches!(layout, NativeValueLayout::Scalar(_)) && layout.byte_count() != 0 {
                        Some(reserve_scratch_region(
                            &mut byte_count,
                            &mut alignment,
                            layout.byte_count(),
                            layout.alignment(),
                            "counted_for scalar argument scratch size overflow",
                        )?)
                    } else {
                        None
                    };
                scalar_operand_offsets.push(offset);
            }
            let pointer_array_byte_count = (2 + invariant_args.len())
                .checked_mul(std::mem::size_of::<*const u8>())
                .ok_or_else(|| {
                    CompilerError::UnsupportedType(
                        "counted_for pointer array scratch size overflow".into(),
                    )
                })?;
            let pointer_array_offset = reserve_scratch_region(
                &mut byte_count,
                &mut alignment,
                pointer_array_byte_count,
                std::mem::align_of::<*const u8>(),
                "counted_for pointer array scratch size overflow",
            )?;
            let output_offset = if result_layout.byte_count() == 0 {
                None
            } else {
                Some(reserve_scratch_region(
                    &mut byte_count,
                    &mut alignment,
                    result_layout.byte_count(),
                    result_layout.alignment(),
                    "counted_for output scratch size overflow",
                )?)
            };
            counted_for_sites.insert(
                *node_ref,
                CountedForScratchPlan {
                    pointer_array_offset,
                    induction_offset,
                    carry_offset,
                    scalar_operand_offsets,
                    output_offset,
                },
            );
        }
        Ok(Self {
            offsets,
            in_place_array_updates,
            gate_zero_offset,
            gate_zero_byte_count,
            call_sites,
            counted_for_sites,
            trace_sites,
            runtime_scalar_offsets,
            runtime_temporary_offsets,
            byte_count,
            alignment,
        })
    }

    /// Rebases this function's local scratch offsets into the package slab.
    fn rebase_offsets(&mut self, base: usize) -> Result<(), CompilerError> {
        let rebase = |offset: &mut usize| -> Result<(), CompilerError> {
            *offset = offset.checked_add(base).ok_or_else(|| {
                CompilerError::UnsupportedType("package scratch offset overflow".into())
            })?;
            Ok(())
        };
        for offset in self.offsets.values_mut() {
            rebase(offset)?;
        }
        if let Some(offset) = &mut self.gate_zero_offset {
            rebase(offset)?;
        }
        for plan in self.call_sites.values_mut() {
            if let Some(offset) = &mut plan.pointer_array_offset {
                rebase(offset)?;
            }
            for offset in plan.scalar_operand_offsets.iter_mut().flatten() {
                rebase(offset)?;
            }
            if let Some(offset) = &mut plan.output_offset {
                rebase(offset)?;
            }
        }
        for plan in self.counted_for_sites.values_mut() {
            rebase(&mut plan.pointer_array_offset)?;
            if let Some(offset) = &mut plan.induction_offset {
                rebase(offset)?;
            }
            if let Some(offset) = &mut plan.carry_offset {
                rebase(offset)?;
            }
            for offset in plan.scalar_operand_offsets.iter_mut().flatten() {
                rebase(offset)?;
            }
            if let Some(offset) = &mut plan.output_offset {
                rebase(offset)?;
            }
        }
        for plan in self.trace_sites.values_mut() {
            rebase(&mut plan.pointer_array_offset)?;
            for offset in plan.scalar_operand_offsets.iter_mut().flatten() {
                rebase(offset)?;
            }
        }
        for offset in self.runtime_scalar_offsets.values_mut() {
            rebase(offset)?;
        }
        for offset in self.runtime_temporary_offsets.iter_mut().flatten() {
            rebase(offset)?;
        }
        Ok(())
    }
}

fn reserve_scratch_region(
    byte_count: &mut usize,
    alignment: &mut usize,
    region_byte_count: usize,
    region_alignment: usize,
    overflow_message: &'static str,
) -> Result<usize, CompilerError> {
    *byte_count = align_up(*byte_count, region_alignment)?;
    let offset = *byte_count;
    *byte_count = byte_count
        .checked_add(region_byte_count)
        .ok_or_else(|| CompilerError::UnsupportedType(overflow_message.into()))?;
    *alignment = (*alignment).max(region_alignment);
    Ok(offset)
}

/// Assigns overlapping scratch offsets to materialized values with disjoint
/// lifetimes.
fn assign_materialized_scratch_offsets(
    body: Body<'_>,
    order: &[NodeRef],
) -> Result<(HashMap<NodeRef, usize>, HashSet<NodeRef>, usize, usize), CompilerError> {
    let function = &*body;
    let return_node = body.return_node();
    let positions = order
        .iter()
        .enumerate()
        .map(|(position, node_ref)| (*node_ref, position))
        .collect::<HashMap<_, _>>();
    let direct_last_uses = direct_last_uses(function, order, return_node);
    let (materialized, in_place_array_updates, owners) =
        plan_scratch_storage_owners(body, order, &direct_last_uses)?;
    let mut last_uses = materialized
        .iter()
        .map(|node_ref| (*node_ref, positions[node_ref]))
        .collect::<HashMap<_, _>>();
    for (position, node_ref) in order.iter().enumerate() {
        for operand in operands(&function.get_node(*node_ref).payload) {
            for owner in owners.get(&operand).into_iter().flatten() {
                let owner_last_use =
                    if aggregate_construction_preloads_scalar_operand(function, *node_ref, operand)
                    {
                        position.saturating_sub(1)
                    } else {
                        position
                    };
                last_uses
                    .entry(*owner)
                    .and_modify(|last_use| *last_use = (*last_use).max(owner_last_use));
            }
        }
    }
    // Only a function return is read after the last scheduled node. Block
    // outputs and writes are stored as soon as their producers run.
    if let Some(ret) = return_node {
        for owner in owners.get(&ret).into_iter().flatten() {
            last_uses
                .entry(*owner)
                .and_modify(|last_use| *last_use = (*last_use).max(order.len()));
        }
    }

    let mut offsets = HashMap::new();
    let mut active = Vec::<ActiveScratchSlot>::new();
    let mut free = Vec::<ScratchSlot>::new();
    let mut byte_count = 0usize;
    let mut alignment = 1usize;
    for (position, node_ref) in order.iter().copied().enumerate() {
        if !materialized.contains(&node_ref) {
            continue;
        }
        let mut still_active = Vec::with_capacity(active.len());
        for allocation in active.drain(..) {
            if allocation.last_use < position {
                free.push(allocation.slot);
            } else {
                still_active.push(allocation);
            }
        }
        active = still_active;

        let node = function.get_node(node_ref);
        let layout = NativeValueLayout::from_type(&node.ty)?;
        let layout_alignment = layout.alignment();
        let layout_byte_count = layout.byte_count();
        let reusable = free
            .iter()
            .enumerate()
            .filter(|(_, slot)| {
                slot.byte_count >= layout_byte_count && slot.offset % layout_alignment == 0
            })
            .min_by_key(|(_, slot)| slot.byte_count)
            .map(|(index, _)| index);
        let slot = if let Some(index) = reusable {
            free.swap_remove(index)
        } else {
            byte_count = align_up(byte_count, layout_alignment)?;
            let slot = ScratchSlot {
                offset: byte_count,
                byte_count: layout_byte_count,
            };
            byte_count = byte_count.checked_add(layout_byte_count).ok_or_else(|| {
                CompilerError::UnsupportedType(format!("scratch size overflow for {}", node.ty))
            })?;
            slot
        };
        offsets.insert(node_ref, slot.offset);
        active.push(ActiveScratchSlot {
            slot,
            last_use: last_uses[&node_ref],
        });
        alignment = alignment.max(layout_alignment);
    }
    Ok((offsets, in_place_array_updates, byte_count, alignment))
}

/// Returns whether lowering reads a scalar operand before writing aggregate
/// destination storage, allowing its backing scratch slot to be reused.
fn aggregate_construction_preloads_scalar_operand(
    function: &ir::NodeGraph,
    node_ref: NodeRef,
    operand: NodeRef,
) -> bool {
    matches!(
        function.get_node(node_ref).payload,
        NodePayload::Array(_) | NodePayload::Tuple(_)
    ) && matches!(
        NativeValueLayout::from_type(&function.get_node(operand).ty),
        Ok(NativeValueLayout::Scalar(_))
    )
}

/// Returns the final use position for each node value.
fn direct_last_uses(
    function: &ir::NodeGraph,
    order: &[NodeRef],
    return_node: Option<NodeRef>,
) -> HashMap<NodeRef, usize> {
    let mut last_uses = order
        .iter()
        .enumerate()
        .map(|(position, node_ref)| (*node_ref, position))
        .collect::<HashMap<_, _>>();
    for (position, node_ref) in order.iter().enumerate() {
        for operand in operands(&function.get_node(*node_ref).payload) {
            last_uses
                .entry(operand)
                .and_modify(|last_use| *last_use = (*last_use).max(position));
        }
    }
    if let Some(ret) = return_node {
        last_uses.insert(ret, order.len());
    }
    last_uses
}

/// Resolves scratch allocations and storage aliases, including array updates
/// that can consume a dead scratch-owned input in place.
fn plan_scratch_storage_owners(
    body: Body<'_>,
    order: &[NodeRef],
    direct_last_uses: &HashMap<NodeRef, usize>,
) -> Result<
    (
        HashSet<NodeRef>,
        HashSet<NodeRef>,
        HashMap<NodeRef, Vec<NodeRef>>,
    ),
    CompilerError,
> {
    let mut materialized = HashSet::new();
    let mut in_place_array_updates = HashSet::new();
    let mut owners = HashMap::<NodeRef, Vec<NodeRef>>::new();
    let mut storage_origins = HashMap::<NodeRef, Vec<BackingStorageOrigin>>::new();
    for (position, node_ref) in order.iter().enumerate() {
        let node = body.get_node(*node_ref);
        let layout = NativeValueLayout::from_type(&node.ty)?;
        let destination = body.has_destination(*node_ref);
        // Block producers with a dedicated destination write straight to it.
        // The destination must stay live even after the final graph use.
        // Function returns still support forwarding a dead scratch array.
        let can_update_in_place = match &node.payload {
            NodePayload::ArrayUpdate { array, indices, .. }
                if !indices.is_empty()
                    && layout.byte_count() != 0
                    && !(destination && matches!(body, Body::Block(_))) =>
            {
                if let Some([BackingStorageOrigin::MaterializedScratch(owner)]) =
                    storage_origins.get(array).map(Vec::as_slice)
                {
                    scratch_owner_is_dead_after_position(
                        *owner,
                        position,
                        &owners,
                        direct_last_uses,
                    )
                } else {
                    false
                }
            }
            _ => false,
        };
        if can_update_in_place {
            in_place_array_updates.insert(*node_ref);
        } else if !destination && needs_materialized_destination(node, &layout) {
            materialized.insert(*node_ref);
        }
        let mut node_owners = if materialized.contains(node_ref) {
            vec![*node_ref]
        } else if can_update_in_place {
            let NodePayload::ArrayUpdate { array, .. } = &node.payload else {
                unreachable!("in-place update decision requires array_update")
            };
            owners.get(array).cloned().unwrap_or_default()
        } else if layout.is_memory_backed() || scalar_storage_view_payload(&node.payload) {
            aliased_storage_operands(&node.payload)
                .into_iter()
                .flat_map(|operand| owners.get(&operand).into_iter().flatten().copied())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        node_owners.sort_by_key(|owner| owner.index);
        node_owners.dedup();
        owners.insert(*node_ref, node_owners);

        let mut node_storage_origins = if materialized.contains(node_ref) {
            vec![BackingStorageOrigin::MaterializedScratch(*node_ref)]
        } else if can_update_in_place {
            let NodePayload::ArrayUpdate { array, .. } = &node.payload else {
                unreachable!("in-place update decision requires array_update")
            };
            storage_origins.get(array).cloned().unwrap_or_default()
        } else if layout.is_memory_backed() || scalar_storage_view_payload(&node.payload) {
            let mut origins = aliased_backing_storage_operands(&node.payload)
                .into_iter()
                .flat_map(|operand| storage_origins.get(&operand).into_iter().flatten().copied())
                .collect::<Vec<_>>();
            if layout.is_memory_backed()
                && matches!(node.payload, NodePayload::Binop(Binop::Gate, _, _))
            {
                // A false gate can return the buffer shared by every gate.
                origins.push(BackingStorageOrigin::SharedGateZero);
            }
            if origins.is_empty() && layout.is_memory_backed() {
                // Inputs, read-only literals, call results, and return
                // destinations must never be reused for in-place updates, even
                // through aliases.
                origins.push(BackingStorageOrigin::NonReusable(*node_ref));
            }
            origins
        } else {
            Vec::new()
        };
        node_storage_origins.sort_by_key(|origin| match origin {
            BackingStorageOrigin::MaterializedScratch(owner) => (0, owner.index),
            BackingStorageOrigin::NonReusable(owner) => (1, owner.index),
            BackingStorageOrigin::SharedGateZero => (2, 0),
        });
        node_storage_origins.dedup();
        storage_origins.insert(*node_ref, node_storage_origins);
    }
    Ok((materialized, in_place_array_updates, owners))
}

/// Returns whether no existing view of a scratch owner survives an update.
fn scratch_owner_is_dead_after_position(
    owner: NodeRef,
    position: usize,
    owners: &HashMap<NodeRef, Vec<NodeRef>>,
    direct_last_uses: &HashMap<NodeRef, usize>,
) -> bool {
    owners.iter().all(|(node_ref, node_owners)| {
        !node_owners.contains(&owner) || direct_last_uses[node_ref] <= position
    })
}

/// Returns whether a scalar result can preserve a view into backing storage.
fn scalar_storage_view_payload(payload: &NodePayload) -> bool {
    matches!(
        payload,
        NodePayload::Unop(Unop::Identity, _)
            | NodePayload::ArrayIndex { .. }
            | NodePayload::TupleIndex { .. }
            | NodePayload::CountedFor { trip_count: 0, .. }
    )
}

/// Returns operands whose backing storage is preserved by a memory-backed view.
fn aliased_storage_operands(payload: &NodePayload) -> Vec<NodeRef> {
    match payload {
        NodePayload::Param | NodePayload::InputPort { .. } | NodePayload::RegisterRead { .. } => {
            Vec::new()
        }
        NodePayload::Unop(Unop::Identity, arg) => vec![*arg],
        NodePayload::ArrayIndex { array, indices, .. } => {
            // Deferred scalar indexing retains the index recipes as well as
            // the array storage until the scalar is actually consumed.
            let mut operands = vec![*array];
            operands.extend(indices.iter().copied());
            operands
        }
        NodePayload::CountedFor {
            init,
            trip_count: 0,
            ..
        } => vec![*init],
        NodePayload::TupleIndex { tuple, .. } => vec![*tuple],
        NodePayload::ArrayUpdate { value, indices, .. } if indices.is_empty() => vec![*value],
        NodePayload::Binop(Binop::Gate, _, gated) => vec![*gated],
        NodePayload::Sel { cases, default, .. }
        | NodePayload::PrioritySel { cases, default, .. } => {
            let mut operands = cases.clone();
            operands.extend(default.iter().copied());
            operands
        }
        _ => Vec::new(),
    }
}

/// Returns only operands whose backing storage is preserved by a memory-backed
/// view.
fn aliased_backing_storage_operands(payload: &NodePayload) -> Vec<NodeRef> {
    match payload {
        NodePayload::ArrayIndex { array, .. } => vec![*array],
        _ => aliased_storage_operands(payload),
    }
}

/// Reserves one shared zero buffer used by memory-backed gate views.
fn reserve_gate_zero_storage(
    function: &ir::NodeGraph,
    order: &[NodeRef],
    byte_count: &mut usize,
    alignment: &mut usize,
) -> Result<(Option<usize>, usize), CompilerError> {
    let mut gate_zero_byte_count = 0usize;
    let mut gate_zero_alignment = 1usize;
    for node_ref in order {
        let node = function.get_node(*node_ref);
        if !matches!(node.payload, NodePayload::Binop(Binop::Gate, _, _)) {
            continue;
        }
        let layout = NativeValueLayout::from_type(&node.ty)?;
        if layout.is_memory_backed() {
            gate_zero_byte_count = gate_zero_byte_count.max(layout.byte_count());
            gate_zero_alignment = gate_zero_alignment.max(layout.alignment());
        }
    }
    if gate_zero_byte_count == 0 {
        return Ok((None, 0));
    }
    *byte_count = align_up(*byte_count, gate_zero_alignment)?;
    let offset = *byte_count;
    *byte_count = (*byte_count)
        .checked_add(gate_zero_byte_count)
        .ok_or_else(|| CompilerError::UnsupportedType("gate zero scratch size overflow".into()))?;
    *alignment = (*alignment).max(gate_zero_alignment);
    Ok((Some(offset), gate_zero_byte_count))
}

fn align_up(value: usize, alignment: usize) -> Result<usize, CompilerError> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
        .ok_or_else(|| CompilerError::UnsupportedType("native layout size overflow".into()))
}

/// Reports whether lowering writes an intermediate to a reusable scratch slot.
fn needs_materialized_destination(node: &ir::Node, layout: &NativeValueLayout) -> bool {
    match layout {
        NativeValueLayout::WideBits(_) => match &node.payload {
            NodePayload::Literal(_)
            | NodePayload::Param
            | NodePayload::InputPort { .. }
            | NodePayload::RegisterRead { .. }
            | NodePayload::Unop(Unop::Identity, _)
            | NodePayload::ArrayIndex { .. }
            | NodePayload::TupleIndex { .. }
            | NodePayload::Binop(Binop::Gate, _, _)
            | NodePayload::Sel { .. }
            | NodePayload::PrioritySel { .. }
            | NodePayload::Invoke { .. }
            | NodePayload::CountedFor { .. } => false,
            NodePayload::ArrayUpdate { indices, .. } => !indices.is_empty(),
            _ => true,
        },
        NativeValueLayout::Array { .. } | NativeValueLayout::Tuple { .. } => match &node.payload {
            NodePayload::ArrayUpdate { indices, .. } => !indices.is_empty(),
            NodePayload::Array(_)
            | NodePayload::Tuple(_)
            | NodePayload::ArrayConcat(_)
            | NodePayload::ArraySlice { .. }
            | NodePayload::Binop(Binop::Umulp | Binop::Smulp, _, _)
            | NodePayload::OneHotSel { .. }
            | NodePayload::ExtNormalizeLeft { .. } => true,
            _ => false,
        },
        NativeValueLayout::Scalar(_) | NativeValueLayout::Token => false,
    }
}

#[derive(Clone)]
enum ComputedValue {
    /// The block builder only consumes these via tuple_index projections.
    BlockResults(cranelift_codegen::ir::Inst),
    /// Bits above the PIR width in the CLIF integer are always zero.
    Scalar(Value),
    ScalarAddress {
        pointer: Value,
        offset: usize,
        layout: ScalarLayout,
    },
    ScalarArrayIndex(Box<DeferredScalarArrayIndex>),
    Address(Value),
    ZeroSizedBits,
    ZeroSized,
}

/// Returns the storage-free value representation appropriate for `layout`.
fn zero_sized_computed_value(layout: &NativeValueLayout) -> ComputedValue {
    match layout {
        NativeValueLayout::Scalar(scalar) if scalar.bit_count == 0 => ComputedValue::ZeroSizedBits,
        _ => ComputedValue::ZeroSized,
    }
}

#[derive(Clone)]
struct DeferredScalarArrayIndex {
    array_pointer: Value,
    dimensions: Vec<DeferredArrayIndexDimension>,
    layout: ScalarLayout,
}

#[derive(Clone)]
struct DeferredArrayIndexDimension {
    index: ComputedValue,
    index_layout: NativeValueLayout,
    element_count: usize,
    element_byte_count: usize,
    statically_in_bounds: bool,
}

#[derive(Clone, Copy)]
struct RuntimeCallbacks {
    record_assert: FuncRef,
    record_cover: FuncRef,
    record_trace: FuncRef,
    wide_binop: FuncRef,
    wide_mulp: FuncRef,
}

fn trace_layout_from_native(layout: &NativeValueLayout) -> TraceValueLayout {
    match layout {
        NativeValueLayout::Scalar(scalar) => TraceValueLayout::Bits {
            bit_count: scalar.bit_count,
            byte_count: scalar.byte_count,
        },
        NativeValueLayout::WideBits(wide) => TraceValueLayout::WideBits {
            bit_count: wide.bit_count,
            limb_count: wide.limb_count,
        },
        NativeValueLayout::Array {
            element,
            element_count,
        } => TraceValueLayout::Array {
            element: Box::new(trace_layout_from_native(element)),
            element_count: *element_count,
        },
        NativeValueLayout::Tuple {
            fields, byte_count, ..
        } => TraceValueLayout::Tuple {
            fields: fields
                .iter()
                .map(|field| TraceTupleFieldLayout {
                    layout: Box::new(trace_layout_from_native(&field.layout)),
                    offset: field.offset,
                })
                .collect(),
            byte_count: *byte_count,
        },
        NativeValueLayout::Token => TraceValueLayout::Token,
    }
}

/// Returns a literal bits value as `usize` when it fits in the host address
/// space.
fn literal_bits_as_usize(value: &IrValue) -> Option<usize> {
    let bytes = value.as_bits().ok()?.to_le_bytes();
    let mut result = 0usize;
    for (index, byte) in bytes.into_iter().enumerate() {
        if index >= std::mem::size_of::<usize>() {
            if byte != 0 {
                return None;
            }
            continue;
        }
        result |= usize::from(byte) << (index * 8);
    }
    Some(result)
}

/// Returns whether an index node is provably below an array dimension from its
/// literal value or its bits type.
fn bits_node_is_statically_less_than(
    function: &ir::NodeGraph,
    node_ref: NodeRef,
    upper_bound: usize,
) -> bool {
    if upper_bound == 0 {
        return false;
    }
    let node = function.get_node(node_ref);
    if let NodePayload::Literal(value) = &node.payload {
        return literal_bits_as_usize(value).is_some_and(|value| value < upper_bound);
    }
    let Type::Bits(bit_count) = &node.ty else {
        return false;
    };
    *bit_count < usize::BITS as usize && (1usize << *bit_count) <= upper_bound
}

fn append_event_metadata(
    function: Body<'_>,
    order: &[NodeRef],
    metadata: &mut CompiledFunctionMetadata,
    block_sites: &mut HashMap<usize, EventSiteMetadata>,
) -> Result<HashMap<NodeRef, u32>, CompilerError> {
    let mut site_ids = HashMap::new();
    for node_ref in order {
        let node = function.get_node(*node_ref);
        let site = match &node.payload {
            NodePayload::Cover { label, .. } => Some(EventSiteMetadata {
                node_text_id: node.text_id,
                kind: EventKind::Cover,
                label: Some(label.clone()),
                message: None,
                format: None,
                verbosity: 0,
                operand_layouts: Vec::new(),
            }),
            NodePayload::Assert { message, label, .. } => Some(EventSiteMetadata {
                node_text_id: node.text_id,
                kind: EventKind::Assert,
                label: Some(label.clone()),
                message: Some(message.clone()),
                format: None,
                verbosity: 0,
                operand_layouts: Vec::new(),
            }),
            NodePayload::Trace {
                format,
                verbosity,
                operands,
                ..
            } => Some(EventSiteMetadata {
                node_text_id: node.text_id,
                kind: EventKind::Trace,
                label: None,
                message: None,
                format: Some(format.clone()),
                verbosity: *verbosity,
                operand_layouts: operands
                    .iter()
                    .map(|operand| {
                        NativeValueLayout::from_type(&function.get_node(*operand).ty)
                            .map(|layout| trace_layout_from_native(&layout))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            }),
            _ => None,
        };
        if let Some(site) = site {
            if let Body::Block(block) = function
                && !block.events.offsets.is_empty()
            {
                site_ids.insert(*node_ref, block.events.offsets[&node.text_id]);
                block_sites.insert(node.text_id, site);
                continue;
            }
            let site_id = u32::try_from(metadata.event_sites.len())
                .map_err(|_| CompilerError::UnsupportedType("too many event sites".into()))?;
            site_ids.insert(*node_ref, site_id);
            metadata.event_sites.push(site);
        }
    }
    Ok(site_ids)
}

/// Follow function returns or block stores, plus effects in either body.
fn reachable_scheduled_order(
    body: Body<'_>,
    schedule: NodeSchedule,
) -> Result<Vec<NodeRef>, CompilerError> {
    let function = &*body;
    let return_node = body.return_node();
    if matches!(body, Body::Function(_)) && return_node.is_none() {
        return Err(CompilerError::InvalidFunction(format!(
            "function '{}' has no return node",
            function.name
        )));
    }
    let mut stack: Vec<_> = body.roots().collect();
    stack.extend(
        function
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| is_observable_effect_root(&node.payload))
            .map(|(index, _)| NodeRef { index }),
    );
    let mut reachable = vec![false; function.nodes.len()];
    while let Some(node_ref) = stack.pop() {
        if node_ref.index >= function.nodes.len() {
            return Err(CompilerError::InvalidFunction(format!(
                "node reference {} is out of bounds",
                node_ref.index
            )));
        }
        if !reachable[node_ref.index] {
            reachable[node_ref.index] = true;
            stack.extend(operands(&function.get_node(node_ref).payload));
        }
    }
    if matches!(schedule, NodeSchedule::Interpreter) {
        return Ok(xlsynth_pir::ir_eval::evaluation_order(function)
            .filter(|nr| reachable[nr.index])
            .collect());
    }
    let reachable_count = reachable
        .iter()
        .filter(|is_reachable| **is_reachable)
        .count();
    let dependencies = function
        .nodes
        .iter()
        .enumerate()
        .map(|(index, _)| {
            if reachable[index] {
                unique_operands(function, NodeRef { index })
            } else {
                Vec::new()
            }
        })
        .collect::<Vec<_>>();
    let mut users = vec![Vec::<NodeRef>::new(); function.nodes.len()];
    for (index, is_reachable) in reachable.iter().copied().enumerate() {
        if !is_reachable {
            continue;
        }
        for operand in &dependencies[index] {
            users[operand.index].push(NodeRef { index });
        }
    }
    let mut remaining_dependency_count = dependencies.iter().map(Vec::len).collect::<Vec<_>>();
    let mut remaining_user_count = users.iter().map(Vec::len).collect::<Vec<_>>();
    let is_scalar = function
        .nodes
        .iter()
        .map(|node| scheduling_is_scalar(&node.ty))
        .collect::<Result<Vec<_>, _>>()?;
    let scheduling_priority = |node_ref: NodeRef, remaining_user_count: &[usize]| {
        let scalar_operand_count = dependencies[node_ref.index]
            .iter()
            .filter(|operand| is_scalar[operand.index])
            .count();
        let scalars_freed = dependencies[node_ref.index]
            .iter()
            .filter(|operand| is_scalar[operand.index] && remaining_user_count[operand.index] == 1)
            .count();
        let scalar_result_allocated = usize::from(
            is_scalar[node_ref.index]
                && (remaining_user_count[node_ref.index] != 0 || Some(node_ref) == return_node),
        );
        (
            scheduling_gain(scalars_freed, scalar_result_allocated),
            scalar_operand_count,
            Reverse(node_ref.index),
        )
    };
    let mut eligible = reachable
        .iter()
        .copied()
        .enumerate()
        .filter(|(index, is_reachable)| *is_reachable && remaining_dependency_count[*index] == 0)
        .map(|(index, _)| scheduling_priority(NodeRef { index }, &remaining_user_count))
        .collect::<BinaryHeap<_>>();
    let mut scheduled = vec![false; function.nodes.len()];
    let mut order = Vec::with_capacity(reachable_count);
    while let Some(priority @ (_, _, Reverse(index))) = eligible.pop() {
        if scheduled[index] {
            continue;
        }
        let node_ref = NodeRef { index };
        let current_priority = scheduling_priority(node_ref, &remaining_user_count);
        if priority != current_priority {
            eligible.push(current_priority);
            continue;
        }
        scheduled[index] = true;
        order.push(node_ref);
        for operand in &dependencies[index] {
            remaining_user_count[operand.index] -= 1;
            if is_scalar[operand.index] && remaining_user_count[operand.index] == 1 {
                for user in &users[operand.index] {
                    if !scheduled[user.index] && remaining_dependency_count[user.index] == 0 {
                        eligible.push(scheduling_priority(*user, &remaining_user_count));
                    }
                }
            }
        }
        for user in &users[index] {
            remaining_dependency_count[user.index] -= 1;
            if remaining_dependency_count[user.index] == 0 {
                eligible.push(scheduling_priority(*user, &remaining_user_count));
            }
        }
    }
    if order.len() != reachable_count {
        return Err(CompilerError::InvalidFunction(format!(
            "function '{}' contains a dependency cycle",
            function.name
        )));
    }
    Ok(order)
}

/// Returns the estimated scalar-register pressure reduction from one node.
fn scheduling_gain(scalars_freed: usize, scalar_results_allocated: usize) -> i128 {
    let scalars_freed = i128::try_from(scalars_freed).unwrap_or(i128::MAX);
    let scalar_results_allocated = i128::try_from(scalar_results_allocated).unwrap_or(i128::MAX);
    scalars_freed.saturating_sub(scalar_results_allocated)
}

/// Returns the distinct operands of `node_ref` in stable operand order.
fn unique_operands(function: &ir::NodeGraph, node_ref: NodeRef) -> Vec<NodeRef> {
    let mut seen = HashSet::new();
    operands(&function.get_node(node_ref).payload)
        .into_iter()
        .filter(|operand| seen.insert(*operand))
        .collect()
}

/// Returns whether a PIR value occupies one scalar Cranelift SSA register.
fn scheduling_is_scalar(ty: &Type) -> Result<bool, CompilerError> {
    let layout = NativeValueLayout::from_type(ty)?;
    Ok(matches!(layout, NativeValueLayout::Scalar(_)))
}

fn declare_runtime_callbacks<M: Module>(
    module: &mut M,
    function: &mut cranelift_codegen::ir::Function,
    pointer_type: ClifType,
) -> Result<RuntimeCallbacks, CompilerError> {
    let mut site_signature = module.make_signature();
    site_signature.params.push(AbiParam::new(pointer_type));
    site_signature.params.push(AbiParam::new(types::I32));
    let assert_id = module
        .declare_function(
            "xlsynth_pir_record_assert",
            Linkage::Import,
            &site_signature,
        )
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    let mut cover_signature = site_signature.clone();
    cover_signature.params.push(AbiParam::new(types::I32));
    let cover_id = module
        .declare_function(
            "xlsynth_pir_record_cover_predicate",
            Linkage::Import,
            &cover_signature,
        )
        .map_err(|error| CompilerError::Backend(error.to_string()))?;

    let mut trace_signature = site_signature;
    trace_signature.params.push(AbiParam::new(pointer_type));
    let trace_id = module
        .declare_function(
            "xlsynth_pir_record_trace",
            Linkage::Import,
            &trace_signature,
        )
        .map_err(|error| CompilerError::Backend(error.to_string()))?;

    let mut wide_binop_signature = module.make_signature();
    wide_binop_signature.params.extend([
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(types::I32),
    ]);
    let wide_binop_id = module
        .declare_function(
            "xlsynth_pir_runtime_wide_binop",
            Linkage::Import,
            &wide_binop_signature,
        )
        .map_err(|error| CompilerError::Backend(error.to_string()))?;

    let mut mulp_signature = module.make_signature();
    mulp_signature.params.extend([
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(types::I32),
    ]);
    let wide_mulp_id = module
        .declare_function(
            "xlsynth_pir_runtime_wide_mulp",
            Linkage::Import,
            &mulp_signature,
        )
        .map_err(|error| CompilerError::Backend(error.to_string()))?;
    Ok(RuntimeCallbacks {
        record_assert: module.declare_func_in_func(assert_id, function),
        record_cover: module.declare_func_in_func(cover_id, function),
        record_trace: module.declare_func_in_func(trace_id, function),
        wide_binop: module.declare_func_in_func(wide_binop_id, function),
        wide_mulp: module.declare_func_in_func(wide_mulp_id, function),
    })
}

fn lower_function(
    plan: &PlannedFunction<'_>,
    planned: &PlannedFunctions<'_>,
    function_targets: &HashMap<String, FuncRef>,
    maps: &HashMap<NodeRef, batch::Kernel>,
    runtime_callbacks: RuntimeCallbacks,
    module: &mut dyn PirModule,
    literals: &mut LiteralPool,
    builder: &mut FunctionBuilder<'_>,
) -> Result<(), CompilerError> {
    let body = plan.function;
    let order = &plan.order;
    let scratch_plan = &plan.scratch_plan;
    let event_sites = &plan.event_sites;
    let function = &*body;
    let config = module.target_config();
    let pointer_type = config.pointer_type();
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);
    let direct_results = plan
        .internal_abi
        .as_ref()
        .is_some_and(|abi| abi.returns.is_some());
    let EntryBuffers {
        output_pointer,
        scratch_pointer,
        execution_context,
        next_state,
        event_base,
    } = EntryBuffers::bind(builder, entry, plan, pointer_type);
    let event_base = match body {
        Body::Block(b) if !b.events.sites.is_empty() => {
            let first = planned.metadata.event_sites.len() - b.events.sites.len();
            Some(builder.ins().iconst(types::I32, first as i64))
        }
        _ => event_base,
    };
    if let Some(offset) = scratch_plan.gate_zero_offset {
        let gate_zero_pointer = pointer_at_offset(builder, scratch_pointer, offset);
        emit_memory_zero(
            builder,
            gate_zero_pointer,
            scratch_plan.gate_zero_byte_count,
        )?;
    }
    let parameter_indices = body
        .params()
        .iter()
        .copied()
        .enumerate()
        .map(|(index, parameter)| (parameter, index))
        .collect::<HashMap<_, _>>();
    let mut values = vec![None; function.nodes.len()];

    for node_ref in order {
        let node = function.get_node(*node_ref);
        let layout = NativeValueLayout::from_type(&node.ty)?;
        // Give materializing operations their first destination directly.
        // A block may have several stores for this node. A function's only
        // destination is its ordinary return value.
        let stores = match body {
            Body::Block(c) => c
                .stores
                .get(node_ref)
                .map(Vec::as_slice)
                .unwrap_or_default(),
            Body::Function(_) => &[],
        };
        let result_base = output_pointer;
        let destination = |builder: &mut FunctionBuilder<'_>, store: block::Store| {
            let (base, offset) = match store {
                block::Store::Result(offset) => (result_base, offset),
                block::Store::Register(offset) => (next_state.expect("stateful cycle"), offset),
            };
            pointer_at_offset(builder, base, offset)
        };
        let output_pointer = stores
            .first()
            .map_or(result_base, |&store| destination(builder, store));
        let return_node = body.has_destination(*node_ref).then_some(*node_ref);
        let node_destination = |builder: &mut FunctionBuilder<'_>| {
            materialized_destination(
                builder,
                *node_ref,
                return_node,
                output_pointer,
                scratch_pointer,
                scratch_plan,
            )
        };
        let mut value = match &node.payload {
            NodePayload::Param
            | NodePayload::InputPort { .. }
            | NodePayload::RegisterRead { .. } => {
                let param_index = parameter_indices.get(node_ref).copied().ok_or_else(|| {
                    CompilerError::InvalidFunction(format!(
                        "parameter node {} is absent from the signature",
                        node.text_id
                    ))
                })?;
                let (param_index, offset) = match body {
                    Body::Function(_) => (param_index, 0),
                    Body::Block(c) => c.sources[param_index],
                };
                if plan.internal_abi.is_some() {
                    let arg = builder.block_params(entry)[param_index];
                    // A scalar register read can still be a field of a packed
                    // state pointer. Consult the argument's native layout.
                    if let Some(scalar) = plan.param_layouts[param_index].as_scalar() {
                        ComputedValue::Scalar(mask_value(builder, arg, scalar))
                    } else {
                        let pointer = pointer_at_offset(builder, arg, offset);
                        load_value_from_storage(builder, pointer, &layout)
                    }
                } else {
                    let inputs_pointer = builder.block_params(entry)[0];
                    let param_pointer = builder.ins().load(
                        pointer_type,
                        MemFlags::new(),
                        inputs_pointer,
                        (param_index * std::mem::size_of::<*const u8>()) as i32,
                    );
                    let pointer = pointer_at_offset(builder, param_pointer, offset);
                    load_value_from_storage(builder, pointer, &layout)
                }
            }
            NodePayload::Literal(literal) => match &layout {
                NativeValueLayout::Scalar(scalar) => {
                    ComputedValue::Scalar(lower_scalar_literal(builder, literal, *scalar)?)
                }
                NativeValueLayout::Token => ComputedValue::ZeroSized,
                NativeValueLayout::Array { .. } | NativeValueLayout::Tuple { .. }
                    if layout.byte_count() == 0 =>
                {
                    ComputedValue::ZeroSized
                }
                NativeValueLayout::WideBits(_)
                | NativeValueLayout::Array { .. }
                | NativeValueLayout::Tuple { .. } => {
                    ComputedValue::Address(literals.address(module, builder, &layout, literal)?)
                }
            },
            NodePayload::AfterAll(_) => ComputedValue::ZeroSized,
            NodePayload::Cover { predicate, .. } => {
                let site_id = event_site_id(builder, event_base, event_sites, *node_ref, node)?;
                let predicate = scalar_value_for(builder, &mut values, *predicate)?;
                let predicate = builder.ins().uextend(types::I32, predicate);
                // Record false predicates too, so an encountered zero-count
                // cover remains distinct from a site in an unexecuted body.
                builder.ins().call(
                    runtime_callbacks.record_cover,
                    &[execution_context, site_id, predicate],
                );
                ComputedValue::ZeroSized
            }
            NodePayload::Assert {
                activate,
                token: _,
                message: _,
                label: _,
            } => {
                let site_id = event_site_id(builder, event_base, event_sites, *node_ref, node)?;
                let condition = scalar_value_for(builder, &mut values, *activate)?;
                let failed = builder.ins().icmp_imm(IntCC::Equal, condition, 0);
                emit_conditional_site_call(
                    builder,
                    failed,
                    runtime_callbacks.record_assert,
                    execution_context,
                    site_id,
                );
                ComputedValue::ZeroSized
            }
            NodePayload::Trace {
                activated,
                operands,
                token: _,
                format: _,
                verbosity: _,
            } => {
                let site_id = event_site_id(builder, event_base, event_sites, *node_ref, node)?;
                let operand_pointers = lower_trace_operand_pointers(
                    builder,
                    function,
                    *node_ref,
                    operands,
                    &values,
                    scratch_pointer,
                    scratch_plan,
                    pointer_type,
                )?;
                let activated = scalar_value_for(builder, &mut values, *activated)?;
                emit_conditional_trace_call(
                    builder,
                    activated,
                    runtime_callbacks.record_trace,
                    execution_context,
                    site_id,
                    operand_pointers,
                );
                ComputedValue::ZeroSized
            }
            NodePayload::Invoke { to_apply, .. } | NodePayload::Map { to_apply, .. } => {
                let callee = &planned.plans[to_apply];
                let child_next = if callee.function.has_state() {
                    let Body::Block(caller) = body else {
                        return Err(CompilerError::InvalidFunction(
                            "only blocks can call stateful blocks".into(),
                        ));
                    };
                    let NodePayload::Invoke { operands, .. } = &node.payload else {
                        return Err(CompilerError::InvalidFunction(
                            "cannot map a stateful block".into(),
                        ));
                    };
                    // The last operand is a direct view into the current
                    // buffer. Both buffers have exactly the same hierarchy
                    // layout.
                    let src = operands
                        .last()
                        .and_then(|r| parameter_indices.get(r))
                        .ok_or_else(|| {
                            CompilerError::InvalidFunction("missing child state".into())
                        })?;
                    let (_, offset) = caller.sources[*src];
                    Some(pointer_at_offset(
                        builder,
                        next_state.expect("stateful caller"),
                        offset,
                    ))
                } else {
                    None
                };
                let child_base = if callee.takes_event_base {
                    let Body::Block(caller) = body else {
                        return Err(CompilerError::InvalidFunction(
                            "only blocks may call blocks".into(),
                        ));
                    };
                    let offset = caller.events.offsets[&node.text_id];
                    Some(
                        builder
                            .ins()
                            .iadd_imm(event_base.expect("parent block events"), i64::from(offset)),
                    )
                } else {
                    None
                };
                if let Some(abi) = &callee.internal_abi {
                    let NodePayload::Invoke { operands, .. } = &node.payload else {
                        return Err(CompilerError::InvalidFunction(
                            "map requires a pointer-table callee".into(),
                        ));
                    };
                    abi.emit_call(
                        builder,
                        function_targets[to_apply],
                        callee,
                        operands,
                        &mut values,
                        scratch_plan.call_sites.get(node_ref),
                        scratch_pointer,
                        child_next,
                        execution_context,
                        child_base,
                        config,
                    )?
                } else {
                    lower_call(
                        builder,
                        function,
                        *node_ref,
                        to_apply,
                        maps.get(node_ref),
                        &values,
                        &layout,
                        child_next,
                        child_base,
                        scratch_pointer,
                        execution_context,
                        scratch_plan,
                        function_targets,
                        config,
                    )?
                }
            }
            NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } => lower_counted_for(
                builder,
                function,
                *node_ref,
                *init,
                *trip_count,
                *stride,
                body,
                invariant_args,
                &values,
                &layout,
                scratch_pointer,
                execution_context,
                scratch_plan,
                &planned.plans[body].param_layouts[0],
                function_targets,
                pointer_type,
            )?,
            NodePayload::Unop(Unop::Identity, arg) if layout.as_scalar().is_none() => {
                computed_value_for(&values, *arg)?
            }
            NodePayload::Unop(op @ (Unop::Not | Unop::Neg | Unop::Reverse), arg)
                if matches!(&layout, NativeValueLayout::WideBits(_)) =>
            {
                let destination = materialized_destination(
                    builder,
                    *node_ref,
                    return_node,
                    output_pointer,
                    scratch_pointer,
                    scratch_plan,
                )?;
                lower_wide_bitwise_unop(
                    builder,
                    destination,
                    computed_value_for(&values, *arg)?,
                    &NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                    expect_wide_layout(&layout)?,
                    *op,
                )?;
                ComputedValue::Address(destination)
            }
            NodePayload::Unop(op @ (Unop::OrReduce | Unop::AndReduce | Unop::XorReduce), arg)
                if matches!(
                    NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                    NativeValueLayout::WideBits(_)
                ) =>
            {
                let NativeValueLayout::WideBits(arg_layout) =
                    NativeValueLayout::from_type(&function.get_node(*arg).ty)?
                else {
                    unreachable!("guard checks wide argument")
                };
                ComputedValue::Scalar(lower_wide_reduction(
                    builder,
                    computed_value_for(&values, *arg)?,
                    arg_layout,
                    *op,
                ))
            }
            NodePayload::Unop(op, arg) => {
                let scalar_layout = require_scalar_layout(&layout)?;
                let arg_value = scalar_value_for(builder, &mut values, *arg)?;
                let arg_layout = ScalarLayout::from_type(&function.get_node(*arg).ty)?;
                let raw = match op {
                    Unop::Identity => arg_value,
                    Unop::Not => builder.ins().bnot(arg_value),
                    Unop::Neg => builder.ins().ineg(arg_value),
                    Unop::Reverse => {
                        let reversed = builder.ins().bitrev(arg_value);
                        let padding = arg_layout.storage_bit_count() - arg_layout.bit_count;
                        if padding == 0 {
                            reversed
                        } else {
                            builder.ins().ushr_imm(reversed, padding as i64)
                        }
                    }
                    Unop::OrReduce => builder.ins().icmp_imm(IntCC::NotEqual, arg_value, 0),
                    Unop::AndReduce => {
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, arg_value, arg_layout.mask() as i64)
                    }
                    Unop::XorReduce => {
                        let population = builder.ins().popcnt(arg_value);
                        let parity = builder.ins().band_imm(population, 1);
                        resize_unsigned(builder, parity, arg_layout, scalar_layout)
                    }
                };
                ComputedValue::Scalar(mask_value(builder, raw, scalar_layout))
            }
            NodePayload::Nary(op, args) => {
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    if *op == NaryOp::Concat {
                        lower_wide_concat(builder, function, destination, args, &values, *wide)?;
                    } else {
                        lower_wide_nary(builder, destination, args, &values, *wide, *op)?;
                    }
                    ComputedValue::Address(destination)
                } else {
                    let scalar_layout = require_scalar_layout(&layout)?;
                    ComputedValue::Scalar(lower_nary(
                        builder,
                        function,
                        node,
                        *op,
                        args,
                        &mut values,
                        scalar_layout,
                    )?)
                }
            }
            NodePayload::ArrayConcat(args) => {
                if layout.byte_count() == 0 {
                    ComputedValue::ZeroSized
                } else {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_array_concat(
                        builder,
                        function,
                        destination,
                        args,
                        &mut values,
                        &layout,
                        Some(*node_ref) != return_node,
                    )?;
                    ComputedValue::Address(destination)
                }
            }
            NodePayload::Binop(Binop::Gate, predicate, gated) => {
                let predicate = scalar_value_for(builder, &mut values, *predicate)?;
                lower_gate(
                    builder,
                    scratch_pointer,
                    scratch_plan,
                    predicate,
                    computed_value_for(&values, *gated)?,
                    &layout,
                )?
            }
            NodePayload::Binop(op @ (Binop::Umulp | Binop::Smulp), lhs, rhs) => {
                let destination = materialized_destination(
                    builder,
                    *node_ref,
                    return_node,
                    output_pointer,
                    scratch_pointer,
                    scratch_plan,
                )?;
                let lhs_layout = NativeValueLayout::from_type(&function.get_node(*lhs).ty)?;
                let rhs_layout = NativeValueLayout::from_type(&function.get_node(*rhs).ty)?;
                if layout_contains_wide_bits(&layout)
                    || is_wide_bits(&lhs_layout)
                    || is_wide_bits(&rhs_layout)
                {
                    lower_runtime_wide_mulp(
                        builder,
                        function,
                        destination,
                        *op,
                        *lhs,
                        *rhs,
                        &mut values,
                        &layout,
                        scratch_pointer,
                        scratch_plan,
                        runtime_callbacks.wide_mulp,
                        pointer_type,
                    )?;
                } else {
                    lower_mulp(
                        builder,
                        function,
                        destination,
                        *op,
                        *lhs,
                        *rhs,
                        &mut values,
                        &layout,
                    )?;
                }
                ComputedValue::Address(destination)
            }
            NodePayload::Binop(op @ (Binop::Eq | Binop::Ne), lhs, rhs)
                if NativeValueLayout::from_type(&function.get_node(*lhs).ty)?
                    .is_memory_backed() =>
            {
                let result_layout = require_scalar_layout(&layout)?;
                let operand_layout = NativeValueLayout::from_type(&function.get_node(*lhs).ty)?;
                let equal = lower_value_equality(
                    builder,
                    computed_value_for(&values, *lhs)?,
                    computed_value_for(&values, *rhs)?,
                    &operand_layout,
                )?;
                let compared = if *op == Binop::Eq {
                    equal
                } else {
                    builder.ins().icmp_imm(IntCC::Equal, equal, 0)
                };
                ComputedValue::Scalar(mask_value(builder, compared, result_layout))
            }
            NodePayload::Binop(
                op @ (Binop::Ugt
                | Binop::Uge
                | Binop::Ult
                | Binop::Ule
                | Binop::Sgt
                | Binop::Sge
                | Binop::Slt
                | Binop::Sle),
                lhs,
                rhs,
            ) if matches!(
                NativeValueLayout::from_type(&function.get_node(*lhs).ty)?,
                NativeValueLayout::WideBits(_)
            ) =>
            {
                let NativeValueLayout::WideBits(operand_layout) =
                    NativeValueLayout::from_type(&function.get_node(*lhs).ty)?
                else {
                    unreachable!("guard checks wide operand")
                };
                ComputedValue::Scalar(lower_wide_comparison(
                    builder,
                    computed_value_for(&values, *lhs)?,
                    computed_value_for(&values, *rhs)?,
                    operand_layout,
                    *op,
                )?)
            }
            NodePayload::Binop(op @ (Binop::Add | Binop::Sub), lhs, rhs)
                if matches!(&layout, NativeValueLayout::WideBits(_)) =>
            {
                let destination = materialized_destination(
                    builder,
                    *node_ref,
                    return_node,
                    output_pointer,
                    scratch_pointer,
                    scratch_plan,
                )?;
                lower_wide_add_sub(
                    builder,
                    destination,
                    computed_value_for(&values, *lhs)?,
                    computed_value_for(&values, *rhs)?,
                    expect_wide_layout(&layout)?,
                    *op == Binop::Sub,
                )?;
                ComputedValue::Address(destination)
            }
            NodePayload::Binop(op @ (Binop::Shll | Binop::Shrl | Binop::Shra), lhs, rhs)
                if is_wide_bits(&layout)
                    || is_wide_bits(&NativeValueLayout::from_type(
                        &function.get_node(*rhs).ty,
                    )?) =>
            {
                let count_layout = NativeValueLayout::from_type(&function.get_node(*rhs).ty)?;
                let offset = lower_dynamic_bit_offset(
                    builder,
                    computed_value_for(&values, *rhs)?,
                    &count_layout,
                    bits_bit_count(&layout)?,
                )?;
                lower_limb_shift(
                    builder,
                    computed_value_for(&values, *lhs)?,
                    &layout,
                    &layout,
                    offset,
                    *op,
                    node_destination,
                )?
            }
            NodePayload::Binop(op @ (Binop::Umul | Binop::Smul), lhs, rhs)
                if use_limb_multiply(function, node) =>
            {
                lower_limb_multiply(
                    builder,
                    computed_value_for(&values, *lhs)?,
                    &NativeValueLayout::from_type(&function.get_node(*lhs).ty)?,
                    computed_value_for(&values, *rhs)?,
                    &NativeValueLayout::from_type(&function.get_node(*rhs).ty)?,
                    *op == Binop::Smul,
                    &layout,
                    node_destination,
                )?
            }
            NodePayload::Binop(
                op @ (Binop::Umul
                | Binop::Smul
                | Binop::Udiv
                | Binop::Sdiv
                | Binop::Umod
                | Binop::Smod),
                lhs,
                rhs,
            ) if is_wide_bits(&layout)
                || is_wide_bits(&NativeValueLayout::from_type(&function.get_node(*lhs).ty)?)
                || is_wide_bits(&NativeValueLayout::from_type(&function.get_node(*rhs).ty)?) =>
            {
                let operation = match op {
                    Binop::Umul => WideBinaryOp::Umul,
                    Binop::Smul => WideBinaryOp::Smul,
                    Binop::Udiv => WideBinaryOp::Udiv,
                    Binop::Sdiv => WideBinaryOp::Sdiv,
                    Binop::Umod => WideBinaryOp::Umod,
                    Binop::Smod => WideBinaryOp::Smod,
                    _ => unreachable!("wide runtime binop branch"),
                };
                lower_runtime_wide_binop(
                    builder,
                    function,
                    *node_ref,
                    return_node,
                    output_pointer,
                    scratch_pointer,
                    scratch_plan,
                    runtime_callbacks.wide_binop,
                    pointer_type,
                    *lhs,
                    *rhs,
                    &mut values,
                    &layout,
                    operation,
                )?
            }
            NodePayload::Binop(op, lhs, rhs) => {
                let scalar_layout = require_scalar_layout(&layout)?;
                ComputedValue::Scalar(lower_binop(
                    builder,
                    function,
                    node,
                    *op,
                    *lhs,
                    *rhs,
                    &mut values,
                    scalar_layout,
                )?)
            }
            NodePayload::ZeroExt { arg, .. } => {
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_wide_resize(
                        builder,
                        destination,
                        computed_value_for(&values, *arg)?,
                        &NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                        *wide,
                        false,
                    )?;
                    ComputedValue::Address(destination)
                } else {
                    let layout = require_scalar_layout(&layout)?;
                    let arg_layout = ScalarLayout::from_type(&function.get_node(*arg).ty)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    let resized = resize_unsigned(builder, arg, arg_layout, layout);
                    ComputedValue::Scalar(mask_value(builder, resized, layout))
                }
            }
            NodePayload::SignExt { arg, .. } => {
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_wide_resize(
                        builder,
                        destination,
                        computed_value_for(&values, *arg)?,
                        &NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                        *wide,
                        true,
                    )?;
                    ComputedValue::Address(destination)
                } else {
                    let layout = require_scalar_layout(&layout)?;
                    let arg_layout = ScalarLayout::from_type(&function.get_node(*arg).ty)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    let signed = signed_value(builder, arg, arg_layout);
                    let resized = resize_signed(builder, signed, arg_layout, layout);
                    ComputedValue::Scalar(mask_value(builder, resized, layout))
                }
            }
            NodePayload::BitSlice { arg, start, width } => {
                let arg_native_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                if start.saturating_add(*width) > bits_bit_count(&arg_native_layout)? {
                    return Err(CompilerError::UnsupportedNode(format!(
                        "out-of-bounds bit_slice at node {}",
                        node.text_id
                    )));
                }
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_wide_static_slice(
                        builder,
                        destination,
                        computed_value_for(&values, *arg)?,
                        &arg_native_layout,
                        *start,
                        *wide,
                    )?;
                    ComputedValue::Address(destination)
                } else if matches!(arg_native_layout, NativeValueLayout::WideBits(_)) {
                    let scalar_layout = require_scalar_layout(&layout)?;
                    let window = load_zero_window(
                        builder,
                        computed_value_for(&values, *arg)?,
                        &arg_native_layout,
                        *start,
                    )?;
                    let resized = if scalar_layout.clif_type() == types::I64 {
                        window
                    } else {
                        builder.ins().ireduce(scalar_layout.clif_type(), window)
                    };
                    ComputedValue::Scalar(mask_value(builder, resized, scalar_layout))
                } else {
                    let scalar_layout = require_scalar_layout(&layout)?;
                    let arg_layout = require_scalar_layout(&arg_native_layout)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    let shifted = if *start == 0 {
                        arg
                    } else {
                        builder.ins().ushr_imm(arg, *start as i64)
                    };
                    let resized = resize_unsigned(builder, shifted, arg_layout, scalar_layout);
                    ComputedValue::Scalar(mask_value(builder, resized, scalar_layout))
                }
            }
            NodePayload::DynamicBitSlice {
                arg,
                start,
                width: _,
            } => {
                let arg_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                let start_layout = NativeValueLayout::from_type(&function.get_node(*start).ty)?;
                if is_wide_bits(&layout) || is_wide_bits(&arg_layout) || is_wide_bits(&start_layout)
                {
                    lower_direct_dynamic_bit_slice(
                        builder,
                        computed_value_for(&values, *arg)?,
                        &arg_layout,
                        computed_value_for(&values, *start)?,
                        &start_layout,
                        &layout,
                        node_destination,
                    )?
                } else {
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    let start = scalar_value_for(builder, &mut values, *start)?;
                    ComputedValue::Scalar(lower_dynamic_bit_slice(
                        builder,
                        arg,
                        require_scalar_layout(&arg_layout)?,
                        start,
                        require_scalar_layout(&start_layout)?,
                        require_scalar_layout(&layout)?,
                    ))
                }
            }
            NodePayload::BitSliceUpdate {
                arg,
                start,
                update_value,
            } => {
                let start_layout = NativeValueLayout::from_type(&function.get_node(*start).ty)?;
                let update_layout =
                    NativeValueLayout::from_type(&function.get_node(*update_value).ty)?;
                let offset = lower_dynamic_bit_offset(
                    builder,
                    computed_value_for(&values, *start)?,
                    &start_layout,
                    bits_bit_count(&layout)?,
                )?;
                let update = computed_value_for(&values, *update_value)?;
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_wide_bit_slice_update(
                        builder,
                        destination,
                        expect_address(computed_value_for(&values, *arg)?)?,
                        *wide,
                        offset,
                        update,
                        &update_layout,
                    )?;
                    ComputedValue::Address(destination)
                } else {
                    let scalar = require_scalar_layout(&layout)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    // A scalar result can only use the low word of the update.
                    let low = load_raw_bits_limb(builder, update, &update_layout, 0)?;
                    ComputedValue::Scalar(lower_bit_slice_update(
                        builder,
                        arg,
                        scalar,
                        offset,
                        low,
                        bits_bit_count(&update_layout)?,
                    ))
                }
            }
            NodePayload::ExtCarryOut { lhs, rhs, c_in } => {
                let operand_layout = NativeValueLayout::from_type(&function.get_node(*lhs).ty)?;
                let c_in_layout = ScalarLayout::from_type(&function.get_node(*c_in).ty)?;
                if let NativeValueLayout::WideBits(wide) = operand_layout {
                    let c_in = scalar_value_for(builder, &mut values, *c_in)?;
                    ComputedValue::Scalar(lower_wide_ext_carry_out(
                        builder,
                        computed_value_for(&values, *lhs)?,
                        computed_value_for(&values, *rhs)?,
                        c_in,
                        c_in_layout,
                        wide,
                    )?)
                } else {
                    let lhs = scalar_value_for(builder, &mut values, *lhs)?;
                    let rhs = scalar_value_for(builder, &mut values, *rhs)?;
                    let c_in = scalar_value_for(builder, &mut values, *c_in)?;
                    ComputedValue::Scalar(lower_ext_carry_out(
                        builder,
                        lhs,
                        rhs,
                        c_in,
                        require_scalar_layout(&operand_layout)?,
                        c_in_layout,
                        require_scalar_layout(&layout)?,
                    ))
                }
            }
            NodePayload::ExtPrioEncode { arg, lsb_prio } => {
                let scan = if *lsb_prio {
                    BitScan::LowestSet
                } else {
                    BitScan::HighestSet
                };
                let index = lower_bit_scan(
                    builder,
                    computed_value_for(&values, *arg)?,
                    &NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                    scan,
                )?;
                lower_count_result(builder, index, 0, &layout, node_destination)?
            }
            NodePayload::ExtClz { arg, offset, .. } => {
                let count = lower_bit_scan(
                    builder,
                    computed_value_for(&values, *arg)?,
                    &NativeValueLayout::from_type(&function.get_node(*arg).ty)?,
                    BitScan::LeadingZeros,
                )?;
                lower_count_result(builder, count, *offset, &layout, node_destination)?
            }
            NodePayload::ExtNormalizeLeft {
                arg, shift_offset, ..
            } => {
                let arg_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                let input = if arg_layout.as_scalar().is_some() {
                    ComputedValue::Scalar(scalar_value_for(builder, &mut values, *arg)?)
                } else {
                    computed_value_for(&values, *arg)?
                };
                lower_ext_normalize_left(
                    builder,
                    input,
                    &arg_layout,
                    *shift_offset,
                    &layout,
                    node_destination,
                )?
            }
            NodePayload::ExtMaskLow { count } => {
                let count_layout = NativeValueLayout::from_type(&function.get_node(*count).ty)?;
                if is_wide_bits(&layout) || is_wide_bits(&count_layout) {
                    lower_wide_ext_mask_low(
                        builder,
                        computed_value_for(&values, *count)?,
                        &count_layout,
                        &layout,
                        node_destination,
                    )?
                } else {
                    let result_layout = require_scalar_layout(&layout)?;
                    let count = scalar_value_for(builder, &mut values, *count)?;
                    ComputedValue::Scalar(lower_ext_mask_low(
                        builder,
                        count,
                        require_scalar_layout(&count_layout)?,
                        result_layout,
                    ))
                }
            }
            NodePayload::ExtNaryAdd { terms, arch: _ } => {
                let has_wide_term = terms.iter().try_fold(false, |found, term| {
                    NativeValueLayout::from_type(&function.get_node(term.operand).ty)
                        .map(|term_layout| found || is_wide_bits(&term_layout))
                })?;
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_wide_ext_nary_add(builder, function, destination, terms, &values, *wide)?;
                    ComputedValue::Address(destination)
                } else if has_wide_term {
                    let result_layout = require_scalar_layout(&layout)?;
                    ComputedValue::Scalar(lower_mixed_ext_nary_add(
                        builder,
                        function,
                        terms,
                        &mut values,
                        result_layout,
                    )?)
                } else {
                    let result_layout = require_scalar_layout(&layout)?;
                    ComputedValue::Scalar(lower_ext_nary_add(
                        builder,
                        function,
                        terms,
                        &mut values,
                        result_layout,
                    )?)
                }
            }
            NodePayload::Array(args) => {
                if layout.byte_count() == 0 {
                    ComputedValue::ZeroSized
                } else {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_array_construction(
                        builder,
                        destination,
                        args,
                        &values,
                        &layout,
                        Some(*node_ref) != return_node,
                    )?;
                    ComputedValue::Address(destination)
                }
            }
            NodePayload::Tuple(args) => {
                if layout.byte_count() == 0 {
                    ComputedValue::ZeroSized
                } else {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_tuple_construction(
                        builder,
                        destination,
                        args,
                        &values,
                        &layout,
                        Some(*node_ref) != return_node,
                    )?;
                    ComputedValue::Address(destination)
                }
            }
            NodePayload::TupleIndex { tuple, index } => {
                // Reuse a callee's result layout across all of its output
                // projections.
                let source = function.get_node(*tuple);
                let tuple_layout = match &source.payload {
                    NodePayload::Invoke { to_apply, .. } => &planned.plans[to_apply].result_layout,
                    _ => &NativeValueLayout::from_type(&source.ty)?,
                };
                lower_tuple_index(
                    builder,
                    *tuple,
                    *index,
                    &values,
                    &layout,
                    tuple_layout,
                    node,
                )?
            }
            // Concrete execution always clamps reads and ignores out-of-range
            // updates, regardless of the assumed_in_bounds annotation.
            NodePayload::ArrayIndex { array, indices, .. } => lower_array_index(
                builder,
                function,
                node,
                *array,
                indices,
                &mut values,
                &layout,
                pointer_type,
            )?,
            NodePayload::ArraySlice {
                array,
                start,
                width: _,
            } => {
                if layout.byte_count() == 0 {
                    ComputedValue::ZeroSized
                } else {
                    let destination = materialized_destination(
                        builder,
                        *node_ref,
                        return_node,
                        output_pointer,
                        scratch_pointer,
                        scratch_plan,
                    )?;
                    lower_array_slice(
                        builder,
                        function,
                        destination,
                        *array,
                        *start,
                        &values,
                        &layout,
                        pointer_type,
                        Some(*node_ref) != return_node,
                    )?;
                    ComputedValue::Address(destination)
                }
            }
            NodePayload::ArrayUpdate {
                array,
                value,
                indices,
                ..
            } => lower_array_update(
                builder,
                function,
                node,
                *node_ref,
                return_node,
                output_pointer,
                scratch_pointer,
                scratch_plan,
                *array,
                *value,
                indices,
                &mut values,
                &layout,
                pointer_type,
            )?,
            NodePayload::Sel {
                selector,
                cases,
                default,
            } => lower_sel(
                builder,
                function,
                scratch_pointer,
                scratch_plan,
                *selector,
                cases,
                *default,
                &mut values,
                &layout,
            )?,
            NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => lower_priority_sel(
                builder,
                function,
                node,
                scratch_pointer,
                scratch_plan,
                *selector,
                cases,
                *default,
                &mut values,
                &layout,
            )?,
            NodePayload::OneHotSel { selector, cases } => lower_one_hot_sel(
                builder,
                function,
                node,
                *node_ref,
                return_node,
                output_pointer,
                scratch_pointer,
                scratch_plan,
                *selector,
                cases,
                &mut values,
                &layout,
            )?,
            NodePayload::OneHot { arg, lsb_prio } => {
                let arg_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                if let NativeValueLayout::WideBits(wide) = &layout {
                    let destination = node_destination(builder)?;
                    lower_wide_one_hot(
                        builder,
                        destination,
                        computed_value_for(&values, *arg)?,
                        &arg_layout,
                        *wide,
                        *lsb_prio,
                    )?;
                    ComputedValue::Address(destination)
                } else {
                    let result_layout = require_scalar_layout(&layout)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    ComputedValue::Scalar(lower_one_hot(
                        builder,
                        arg,
                        require_scalar_layout(&arg_layout)?,
                        result_layout,
                        *lsb_prio,
                    ))
                }
            }
            NodePayload::Encode { arg } => {
                let arg_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                let result_layout = require_scalar_layout(&layout)?;
                if let NativeValueLayout::WideBits(wide) = &arg_layout {
                    let input = expect_address(computed_value_for(&values, *arg)?)?;
                    ComputedValue::Scalar(lower_wide_encode(builder, input, *wide, result_layout))
                } else {
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    ComputedValue::Scalar(lower_encode(
                        builder,
                        arg,
                        require_scalar_layout(&arg_layout)?,
                        result_layout,
                    ))
                }
            }
            NodePayload::Decode { arg, width: _ } => {
                let arg_layout = NativeValueLayout::from_type(&function.get_node(*arg).ty)?;
                if is_wide_bits(&layout) || is_wide_bits(&arg_layout) {
                    lower_direct_decode(
                        builder,
                        computed_value_for(&values, *arg)?,
                        &arg_layout,
                        &layout,
                        node_destination,
                    )?
                } else {
                    let result_layout = require_scalar_layout(&layout)?;
                    let arg = scalar_value_for(builder, &mut values, *arg)?;
                    ComputedValue::Scalar(lower_decode(
                        builder,
                        arg,
                        require_scalar_layout(&arg_layout)?,
                        result_layout,
                    ))
                }
            }
            _ => return Err(unsupported_node(node)),
        };
        // Store before releasing the producer or its backing storage. For
        // direct aggregate producers the first field is already populated.
        for (i, &store) in stores.iter().enumerate() {
            if direct_results && matches!(store, block::Store::Result(_)) {
                // Capture a deferred load while its backing scratch is live.
                value = ComputedValue::Scalar(materialize_scalar(builder, value)?);
                continue;
            }
            let dest = if i == 0 {
                output_pointer
            } else {
                destination(builder, store)
            };
            if !matches!(value, ComputedValue::Address(src) if src == dest) {
                store_nonoverlapping_value_to_storage(builder, dest, value.clone(), &layout)?;
            }
        }
        values[node_ref.index] = Some(value);
    }

    if let Some(ret) = body.return_node()
        && !direct_results
        && plan.result_layout.byte_count() != 0
    {
        let result = computed_value_for(&values, ret)?;
        // A wide concat can already have written every limb to the result.
        if !matches!(result, ComputedValue::Address(src) if src == output_pointer) {
            store_value_to_storage(builder, output_pointer, result, &plan.result_layout)?;
        }
    }
    if plan.internal_abi.is_some() {
        let mut results = Vec::new();
        if direct_results {
            let sources = match body {
                Body::Function(f) => f.ret_node_ref.as_slice(),
                Body::Block(block) => &block.graph.results,
            };
            for &source in sources {
                results.push(scalar_value_for(builder, &mut values, source)?);
            }
        }
        builder.ins().return_(&results);
    } else {
        let success = builder.ins().iconst(types::I32, 0);
        builder.ins().return_(&[success]);
    }
    Ok(())
}

/// Calls a compiled callee once per invocation or per array element.
#[allow(clippy::too_many_arguments)]
fn lower_call(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node_ref: NodeRef,
    to_apply: &str,
    kernel: Option<&batch::Kernel>,
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    next_state: Option<Value>,
    event_base: Option<Value>,
    scratch_pointer: Value,
    execution_context: Value,
    scratch_plan: &ScratchPlan,
    function_targets: &HashMap<String, FuncRef>,
    config: isa::TargetFrontendConfig,
) -> Result<ComputedValue, CompilerError> {
    let plan = scratch_plan.call_sites.get(&node_ref).ok_or_else(|| {
        CompilerError::InvalidFunction(format!(
            "call node {} has no scratch assignment",
            function.get_node(node_ref).text_id
        ))
    })?;
    let pointer_type = config.pointer_type();
    let memo = plan
        .memo_offset
        .map(|offset| memo::Entry { offset, config });
    let inputs_pointer = plan
        .pointer_array_offset
        .map(|offset| pointer_at_offset(builder, scratch_pointer, offset))
        .unwrap_or_else(|| builder.ins().iconst(pointer_type, 0));
    let output_pointer = plan
        .output_offset
        .map(|offset| pointer_at_offset(builder, scratch_pointer, offset))
        .unwrap_or_else(|| builder.ins().iconst(pointer_type, 0));
    let target = function_targets.get(to_apply).copied().ok_or_else(|| {
        CompilerError::InvalidFunction(format!("missing lowered function target '{to_apply}'"))
    })?;
    match &function.get_node(node_ref).payload {
        NodePayload::Invoke { operands, .. } => {
            let mut args = Vec::new();
            for (index, operand) in operands.iter().enumerate() {
                let layout = NativeValueLayout::from_type(&function.get_node(*operand).ty)?;
                let pointer = invoke_operand_pointer(
                    builder,
                    computed_value_for(values, *operand)?,
                    &layout,
                    plan.scalar_operand_offsets[index],
                    scratch_pointer,
                    pointer_type,
                )?;
                if memo.is_some() {
                    args.push(memo::Input::Buffer(pointer, layout.byte_count()));
                }
                builder.ins().store(
                    MemFlags::new(),
                    pointer,
                    inputs_pointer,
                    (index * std::mem::size_of::<*const u8>()) as i32,
                );
            }
            let invoke = |b: &mut FunctionBuilder<'_>| {
                emit_checked_compiled_function_call(
                    b,
                    target,
                    inputs_pointer,
                    output_pointer,
                    scratch_pointer,
                    execution_context,
                    next_state,
                    event_base,
                )
            };
            if let Some(mut entry) = memo {
                entry.emit(
                    builder,
                    scratch_pointer,
                    &args,
                    memo::Output::Buffer(output_pointer, result_layout.byte_count()),
                    |b| {
                        invoke(b);
                        None
                    },
                )?;
            } else {
                invoke(builder);
            }
        }
        NodePayload::Map { array, .. } => {
            let input_layout = NativeValueLayout::from_type(&function.get_node(*array).ty)?;
            let (
                NativeValueLayout::Array {
                    element,
                    element_count,
                },
                NativeValueLayout::Array {
                    element: result_element,
                    ..
                },
            ) = (&input_layout, result_layout)
            else {
                return Err(CompilerError::InvalidFunction(
                    "map requires array input and output".into(),
                ));
            };
            let array_pointer = invoke_operand_pointer(
                builder,
                computed_value_for(values, *array)?,
                &input_layout,
                None,
                scratch_pointer,
                pointer_type,
            )?;
            if let Some(kernel) = kernel {
                // The kernel writes the same contiguous array as the loop
                // below. Consumers still use the ordinary map result layout.
                kernel.emit(
                    builder,
                    array_pointer,
                    output_pointer,
                    scratch_pointer,
                    memo,
                )?;
                return Ok(ComputedValue::Address(output_pointer));
            }
            // Keep a single native call site regardless of array length. The
            // callee still runs for every zero-sized element to preserve
            // events.
            let header = builder.create_block();
            let body = builder.create_block();
            let done = builder.create_block();
            let index = builder.append_block_param(header, pointer_type);
            let zero = builder.ins().iconst(pointer_type, 0);
            builder.ins().jump(header, &[zero.into()]);
            builder.switch_to_block(header);
            let in_bounds =
                builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, index, *element_count as i64);
            builder.ins().brif(in_bounds, body, &[], done, &[]);
            builder.switch_to_block(body);
            builder.seal_block(body);
            let input_element = array_element_pointer_from_address_index(
                builder,
                array_pointer,
                index,
                element.byte_count(),
            );
            let output_element = array_element_pointer_from_address_index(
                builder,
                output_pointer,
                index,
                result_element.byte_count(),
            );
            builder
                .ins()
                .store(MemFlags::new(), input_element, inputs_pointer, 0);
            emit_checked_compiled_function_call(
                builder,
                target,
                inputs_pointer,
                output_element,
                scratch_pointer,
                execution_context,
                None,
                None,
            );
            let next = builder.ins().iadd_imm(index, 1);
            builder.ins().jump(header, &[next.into()]);
            builder.seal_block(header);
            builder.switch_to_block(done);
            builder.seal_block(done);
        }
        _ => unreachable!("expected invoke or map in call lowering"),
    }
    Ok(load_value_from_storage(
        builder,
        output_pointer,
        result_layout,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_counted_for(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node_ref: NodeRef,
    init: NodeRef,
    trip_count: usize,
    stride: usize,
    body: &str,
    invariant_args: &[NodeRef],
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    scratch_pointer: Value,
    execution_context: Value,
    scratch_plan: &ScratchPlan,
    induction_layout: &NativeValueLayout,
    function_targets: &HashMap<String, FuncRef>,
    pointer_type: ClifType,
) -> Result<ComputedValue, CompilerError> {
    if trip_count == 0 {
        return computed_value_for(values, init);
    }
    let plan = scratch_plan
        .counted_for_sites
        .get(&node_ref)
        .ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "counted_for node {} has no scratch assignment",
                function.get_node(node_ref).text_id
            ))
        })?;
    let inputs_pointer = pointer_at_offset(builder, scratch_pointer, plan.pointer_array_offset);
    let induction_pointer = plan
        .induction_offset
        .map(|offset| pointer_at_offset(builder, scratch_pointer, offset))
        .unwrap_or_else(|| builder.ins().iconst(pointer_type, 0));
    builder
        .ins()
        .store(MemFlags::new(), induction_pointer, inputs_pointer, 0);
    let init_layout = NativeValueLayout::from_type(&function.get_node(init).ty)?;
    let carry_pointer = plan
        .carry_offset
        .map(|offset| pointer_at_offset(builder, scratch_pointer, offset))
        .unwrap_or_else(|| builder.ins().iconst(pointer_type, 0));
    store_nonoverlapping_value_to_storage(
        builder,
        carry_pointer,
        computed_value_for(values, init)?,
        &init_layout,
    )?;
    builder.ins().store(
        MemFlags::new(),
        carry_pointer,
        inputs_pointer,
        std::mem::size_of::<*const u8>() as i32,
    );
    for (index, invariant) in invariant_args.iter().enumerate() {
        let layout = NativeValueLayout::from_type(&function.get_node(*invariant).ty)?;
        let pointer = invoke_operand_pointer(
            builder,
            computed_value_for(values, *invariant)?,
            &layout,
            plan.scalar_operand_offsets[index],
            scratch_pointer,
            pointer_type,
        )?;
        builder.ins().store(
            MemFlags::new(),
            pointer,
            inputs_pointer,
            ((index + 2) * std::mem::size_of::<*const u8>()) as i32,
        );
    }
    let output_pointer = plan
        .output_offset
        .map(|offset| pointer_at_offset(builder, scratch_pointer, offset))
        .unwrap_or_else(|| builder.ins().iconst(pointer_type, 0));
    let target = function_targets.get(body).copied().ok_or_else(|| {
        CompilerError::InvalidFunction(format!("missing lowered function target '{body}'"))
    })?;

    let loop_header = builder.create_block();
    let loop_body = builder.create_block();
    let loop_done = builder.create_block();
    let iteration = builder.append_block_param(loop_header, types::I64);
    let zero = builder.ins().iconst(types::I64, 0);
    builder.ins().jump(loop_header, &[zero.into()]);

    builder.switch_to_block(loop_header);
    let continue_loop =
        builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, iteration, trip_count as i64);
    builder
        .ins()
        .brif(continue_loop, loop_body, &[], loop_done, &[]);

    builder.switch_to_block(loop_body);
    builder.seal_block(loop_body);
    let induction = if stride == 0 {
        builder.ins().iconst(types::I64, 0)
    } else {
        builder.ins().imul_imm(iteration, stride as i64)
    };
    store_unsigned_i64_to_bits_storage(builder, induction_pointer, induction, induction_layout)?;
    emit_checked_compiled_function_call(
        builder,
        target,
        inputs_pointer,
        output_pointer,
        scratch_pointer,
        execution_context,
        None,
        None,
    );
    let next_carry = load_value_from_storage(builder, output_pointer, result_layout);
    store_nonoverlapping_value_to_storage(builder, carry_pointer, next_carry, result_layout)?;
    let next_iteration = builder.ins().iadd_imm(iteration, 1);
    builder.ins().jump(loop_header, &[next_iteration.into()]);
    builder.seal_block(loop_header);

    builder.switch_to_block(loop_done);
    builder.seal_block(loop_done);
    Ok(load_value_from_storage(
        builder,
        output_pointer,
        result_layout,
    ))
}

fn emit_checked_compiled_function_call(
    builder: &mut FunctionBuilder<'_>,
    target: FuncRef,
    inputs_pointer: Value,
    output_pointer: Value,
    scratch_pointer: Value,
    execution_context: Value,
    next_state: Option<Value>,
    event_base: Option<Value>,
) {
    let mut args = Vec::with_capacity(6);
    args.extend([
        inputs_pointer,
        output_pointer,
        scratch_pointer,
        execution_context,
    ]);
    args.extend(next_state);
    args.extend(event_base);
    let call = builder.ins().call(target, &args);
    let status = builder.inst_results(call)[0];
    let failed = builder.ins().icmp_imm(IntCC::NotEqual, status, 0);
    let return_status = builder.create_block();
    let after = builder.create_block();
    builder.set_cold_block(return_status);
    builder.ins().brif(failed, return_status, &[], after, &[]);
    builder.switch_to_block(return_status);
    builder.seal_block(return_status);
    builder.ins().return_(&[status]);
    builder.switch_to_block(after);
    builder.seal_block(after);
}

fn invoke_operand_pointer(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
    layout: &NativeValueLayout,
    scalar_operand_offset: Option<usize>,
    scratch_pointer: Value,
    pointer_type: ClifType,
) -> Result<Value, CompilerError> {
    match value {
        ComputedValue::Scalar(value) => {
            let Some(offset) = scalar_operand_offset else {
                return Ok(builder.ins().iconst(pointer_type, 0));
            };
            let pointer = pointer_at_offset(builder, scratch_pointer, offset);
            store_value_to_storage(builder, pointer, ComputedValue::Scalar(value), layout)?;
            Ok(pointer)
        }
        ComputedValue::ScalarAddress {
            pointer, offset, ..
        } => Ok(pointer_at_offset(builder, pointer, offset)),
        ComputedValue::ScalarArrayIndex(value) => {
            let value = materialize_scalar(builder, ComputedValue::ScalarArrayIndex(value))?;
            let Some(offset) = scalar_operand_offset else {
                return Ok(builder.ins().iconst(pointer_type, 0));
            };
            let pointer = pointer_at_offset(builder, scratch_pointer, offset);
            store_value_to_storage(builder, pointer, ComputedValue::Scalar(value), layout)?;
            Ok(pointer)
        }
        ComputedValue::Address(pointer) => Ok(pointer),
        ComputedValue::BlockResults(_) => Err(CompilerError::InvalidFunction(
            "block results must be projected before use as arguments".into(),
        )),
        ComputedValue::ZeroSizedBits | ComputedValue::ZeroSized => {
            Ok(builder.ins().iconst(pointer_type, 0))
        }
    }
}

fn event_site_id(
    builder: &mut FunctionBuilder<'_>,
    base: Option<Value>,
    event_sites: &HashMap<NodeRef, u32>,
    node_ref: NodeRef,
    node: &ir::Node,
) -> Result<Value, CompilerError> {
    let offset = event_sites.get(&node_ref).copied().ok_or_else(|| {
        CompilerError::InvalidFunction(format!("missing event metadata for node {}", node.text_id))
    })?;
    Ok(match base {
        Some(base) => builder.ins().iadd_imm(base, i64::from(offset)),
        None => builder.ins().iconst(types::I32, i64::from(offset)),
    })
}

fn emit_conditional_site_call(
    builder: &mut FunctionBuilder<'_>,
    condition: Value,
    callback: FuncRef,
    execution_context: Value,
    site_id: Value,
) {
    let invoke = builder.create_block();
    let after = builder.create_block();
    builder.set_cold_block(invoke);
    builder.ins().brif(condition, invoke, &[], after, &[]);
    builder.switch_to_block(invoke);
    builder.seal_block(invoke);
    builder.ins().call(callback, &[execution_context, site_id]);
    builder.ins().jump(after, &[]);
    builder.switch_to_block(after);
    builder.seal_block(after);
}

fn emit_conditional_trace_call(
    builder: &mut FunctionBuilder<'_>,
    condition: Value,
    callback: FuncRef,
    execution_context: Value,
    site_id: Value,
    operand_pointers: Value,
) {
    let invoke = builder.create_block();
    let after = builder.create_block();
    builder.set_cold_block(invoke);
    builder.ins().brif(condition, invoke, &[], after, &[]);
    builder.switch_to_block(invoke);
    builder.seal_block(invoke);
    builder
        .ins()
        .call(callback, &[execution_context, site_id, operand_pointers]);
    builder.ins().jump(after, &[]);
    builder.switch_to_block(after);
    builder.seal_block(after);
}

#[allow(clippy::too_many_arguments)]
fn lower_trace_operand_pointers(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    trace_node: NodeRef,
    operands: &[NodeRef],
    values: &[Option<ComputedValue>],
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    pointer_type: ClifType,
) -> Result<Value, CompilerError> {
    if operands.is_empty() {
        return Ok(builder.ins().iconst(pointer_type, 0));
    }
    let plan = scratch_plan.trace_sites.get(&trace_node).ok_or_else(|| {
        CompilerError::InvalidFunction("missing trace scratch allocation".to_string())
    })?;
    let pointer_array = pointer_at_offset(builder, scratch_pointer, plan.pointer_array_offset);
    for (index, operand) in operands.iter().enumerate() {
        let layout = NativeValueLayout::from_type(&function.get_node(*operand).ty)?;
        let offset = plan.scalar_operand_offsets[index];
        if layout.as_scalar().is_some() && offset.is_none() {
            return Err(CompilerError::InvalidFunction(
                "missing trace scalar scratch allocation".into(),
            ));
        }
        let pointer = invoke_operand_pointer(
            builder,
            computed_value_for(values, *operand)?,
            &layout,
            offset,
            scratch_pointer,
            pointer_type,
        )?;
        builder.ins().store(
            MemFlags::new(),
            pointer,
            pointer_array,
            (index * std::mem::size_of::<*const u8>()) as i32,
        );
    }
    Ok(pointer_array)
}

fn expect_wide_layout(layout: &NativeValueLayout) -> Result<WideBitsLayout, CompilerError> {
    match layout {
        NativeValueLayout::WideBits(wide) => Ok(*wide),
        _ => Err(CompilerError::InvalidFunction(
            "operation expected a wide bits result layout".into(),
        )),
    }
}

fn bits_bit_count(layout: &NativeValueLayout) -> Result<usize, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => Ok(scalar.bit_count),
        NativeValueLayout::WideBits(wide) => Ok(wide.bit_count),
        _ => Err(CompilerError::InvalidFunction(
            "operation expected a bits-typed value".into(),
        )),
    }
}

fn bits_limb_count(layout: &NativeValueLayout) -> Result<usize, CompilerError> {
    Ok(bits_bit_count(layout)?.div_ceil(64))
}

fn is_wide_bits(layout: &NativeValueLayout) -> bool {
    matches!(layout, NativeValueLayout::WideBits(_))
}

fn layout_contains_wide_bits(layout: &NativeValueLayout) -> bool {
    match layout {
        NativeValueLayout::WideBits(_) => true,
        NativeValueLayout::Array { element, .. } => layout_contains_wide_bits(element),
        NativeValueLayout::Tuple { fields, .. } => fields
            .iter()
            .any(|field| layout_contains_wide_bits(field.layout.as_ref())),
        NativeValueLayout::Scalar(_) | NativeValueLayout::Token => false,
    }
}

/// Keep scalar multiplies on the scalar path. When a wide value is
/// involved, emit at most two result limbs directly, even for wider inputs.
fn use_limb_multiply(function: &ir::NodeGraph, node: &ir::Node) -> bool {
    let NodePayload::Binop(Binop::Umul | Binop::Smul, lhs, rhs) = node.payload else {
        return false;
    };
    let is_wide = |ty: &Type| matches!(ty, Type::Bits(width) if *width > LIMB_BITS);
    matches!(node.ty, Type::Bits(width) if width <= 2 * LIMB_BITS)
        && (is_wide(&node.ty)
            || is_wide(&function.get_node(lhs).ty)
            || is_wide(&function.get_node(rhs).ty))
}

/// Returns whether lowering needs scratch storage for a runtime bits callback.
fn function_uses_runtime_bits_callback(
    function: &ir::NodeGraph,
    order: &[NodeRef],
) -> Result<bool, CompilerError> {
    for node_ref in order {
        let node = function.get_node(*node_ref);
        let may_call_runtime = matches!(
            &node.payload,
            NodePayload::Binop(
                Binop::Umul
                    | Binop::Smul
                    | Binop::Udiv
                    | Binop::Sdiv
                    | Binop::Umod
                    | Binop::Smod
                    | Binop::Umulp
                    | Binop::Smulp,
                _,
                _
            )
        );
        if !may_call_runtime || use_limb_multiply(function, node) {
            continue;
        }
        let result_layout = NativeValueLayout::from_type(&node.ty)?;
        if layout_contains_wide_bits(&result_layout) {
            return Ok(true);
        }
        for operand in operands(&node.payload) {
            let operand_layout = NativeValueLayout::from_type(&function.get_node(operand).ty)?;
            if layout_contains_wide_bits(&operand_layout) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn runtime_width_constant(
    builder: &mut FunctionBuilder<'_>,
    pointer_type: ClifType,
    bit_count: usize,
) -> Result<Value, CompilerError> {
    let bit_count = i64::try_from(bit_count).map_err(|_| {
        CompilerError::UnsupportedType("bit width exceeds the compiler runtime ABI".into())
    })?;
    Ok(builder.ins().iconst(pointer_type, bit_count))
}

fn runtime_scalar_pointer(
    builder: &mut FunctionBuilder<'_>,
    node_ref: NodeRef,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
) -> Result<Value, CompilerError> {
    let offset = scratch_plan
        .runtime_scalar_offsets
        .get(&node_ref)
        .copied()
        .ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "runtime scalar node {} has no scratch assignment",
                node_ref.index
            ))
        })?;
    Ok(pointer_at_offset(builder, scratch_pointer, offset))
}

fn runtime_temporary_pointer(
    builder: &mut FunctionBuilder<'_>,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    index: usize,
) -> Result<Value, CompilerError> {
    let offset = scratch_plan
        .runtime_temporary_offsets
        .get(index)
        .copied()
        .flatten()
        .ok_or_else(|| CompilerError::InvalidFunction("runtime temporary is unavailable".into()))?;
    Ok(pointer_at_offset(builder, scratch_pointer, offset))
}

fn runtime_bits_operand_pointer(
    builder: &mut FunctionBuilder<'_>,
    node_ref: NodeRef,
    value: ComputedValue,
    layout: &NativeValueLayout,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
) -> Result<Value, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let pointer = runtime_scalar_pointer(builder, node_ref, scratch_pointer, scratch_plan)?;
            let value = materialize_scalar(builder, value)?;
            let value = resize_integer_type_unsigned(builder, value, *scalar, types::I64);
            builder.ins().store(MemFlags::new(), value, pointer, 0);
            Ok(pointer)
        }
        NativeValueLayout::WideBits(_) => expect_address(value),
        _ => Err(CompilerError::InvalidFunction(
            "runtime bit operation received a non-bits operand".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn runtime_bits_result_pointer(
    builder: &mut FunctionBuilder<'_>,
    node_ref: NodeRef,
    return_node: Option<NodeRef>,
    output_pointer: Value,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    layout: &NativeValueLayout,
) -> Result<Value, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(_) => {
            runtime_scalar_pointer(builder, node_ref, scratch_pointer, scratch_plan)
        }
        NativeValueLayout::WideBits(_) => materialized_destination(
            builder,
            node_ref,
            return_node,
            output_pointer,
            scratch_pointer,
            scratch_plan,
        ),
        _ => Err(CompilerError::InvalidFunction(
            "runtime bit operation has a non-bits result".into(),
        )),
    }
}

fn load_runtime_bits_result(
    builder: &mut FunctionBuilder<'_>,
    pointer: Value,
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let raw = builder.ins().load(types::I64, MemFlags::new(), pointer, 0);
            let resized = if scalar.clif_type() == types::I64 {
                raw
            } else {
                builder.ins().ireduce(scalar.clif_type(), raw)
            };
            Ok(ComputedValue::Scalar(mask_value(builder, resized, *scalar)))
        }
        NativeValueLayout::WideBits(_) => Ok(ComputedValue::Address(pointer)),
        _ => Err(CompilerError::InvalidFunction(
            "runtime bit operation has a non-bits result".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_runtime_wide_binop(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node_ref: NodeRef,
    return_node: Option<NodeRef>,
    output_pointer: Value,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    callback: FuncRef,
    pointer_type: ClifType,
    lhs: NodeRef,
    rhs: NodeRef,
    values: &[Option<ComputedValue>],
    layout: &NativeValueLayout,
    operation: WideBinaryOp,
) -> Result<ComputedValue, CompilerError> {
    let lhs_layout = NativeValueLayout::from_type(&function.get_node(lhs).ty)?;
    let rhs_layout = NativeValueLayout::from_type(&function.get_node(rhs).ty)?;
    let destination = runtime_bits_result_pointer(
        builder,
        node_ref,
        return_node,
        output_pointer,
        scratch_pointer,
        scratch_plan,
        layout,
    )?;
    let lhs_pointer = runtime_bits_operand_pointer(
        builder,
        lhs,
        computed_value_for(values, lhs)?,
        &lhs_layout,
        scratch_pointer,
        scratch_plan,
    )?;
    let rhs_pointer = runtime_bits_operand_pointer(
        builder,
        rhs,
        computed_value_for(values, rhs)?,
        &rhs_layout,
        scratch_pointer,
        scratch_plan,
    )?;
    let result_width = runtime_width_constant(builder, pointer_type, bits_bit_count(layout)?)?;
    let lhs_width = runtime_width_constant(builder, pointer_type, bits_bit_count(&lhs_layout)?)?;
    let rhs_width = runtime_width_constant(builder, pointer_type, bits_bit_count(&rhs_layout)?)?;
    let operation = builder.ins().iconst(types::I32, operation as u32 as i64);
    builder.ins().call(
        callback,
        &[
            destination,
            result_width,
            lhs_pointer,
            lhs_width,
            rhs_pointer,
            rhs_width,
            operation,
        ],
    );
    load_runtime_bits_result(builder, destination, layout)
}

#[allow(clippy::too_many_arguments)]
fn lower_runtime_wide_mulp(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    op: Binop,
    lhs: NodeRef,
    rhs: NodeRef,
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    callback: FuncRef,
    pointer_type: ClifType,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Tuple { fields, .. } = result_layout else {
        return Err(CompilerError::InvalidFunction(
            "partial-product multiply did not have tuple result type".into(),
        ));
    };
    if fields.len() != 2 || fields[0].layout != fields[1].layout {
        return Err(CompilerError::InvalidFunction(
            "partial-product multiply requires two equal bits tuple fields".into(),
        ));
    }
    let field_layout = fields[0].layout.as_ref();
    let lhs_layout = NativeValueLayout::from_type(&function.get_node(lhs).ty)?;
    let rhs_layout = NativeValueLayout::from_type(&function.get_node(rhs).ty)?;
    let lhs_pointer = runtime_bits_operand_pointer(
        builder,
        lhs,
        computed_value_for(values, lhs)?,
        &lhs_layout,
        scratch_pointer,
        scratch_plan,
    )?;
    let rhs_pointer = runtime_bits_operand_pointer(
        builder,
        rhs,
        computed_value_for(values, rhs)?,
        &rhs_layout,
        scratch_pointer,
        scratch_plan,
    )?;
    let field_pointers = if matches!(field_layout, NativeValueLayout::Scalar(_)) {
        [
            runtime_temporary_pointer(builder, scratch_pointer, scratch_plan, 0)?,
            runtime_temporary_pointer(builder, scratch_pointer, scratch_plan, 1)?,
        ]
    } else {
        [
            pointer_at_offset(builder, destination, fields[0].offset),
            pointer_at_offset(builder, destination, fields[1].offset),
        ]
    };
    let result_width =
        runtime_width_constant(builder, pointer_type, bits_bit_count(field_layout)?)?;
    let lhs_width = runtime_width_constant(builder, pointer_type, bits_bit_count(&lhs_layout)?)?;
    let rhs_width = runtime_width_constant(builder, pointer_type, bits_bit_count(&rhs_layout)?)?;
    let signed = builder
        .ins()
        .iconst(types::I32, i64::from(op == Binop::Smulp));
    builder.ins().call(
        callback,
        &[
            field_pointers[0],
            field_pointers[1],
            result_width,
            lhs_pointer,
            lhs_width,
            rhs_pointer,
            rhs_width,
            signed,
        ],
    );
    if matches!(field_layout, NativeValueLayout::Scalar(_)) {
        for (field, pointer) in fields.iter().zip(field_pointers) {
            let value = load_runtime_bits_result(builder, pointer, field.layout.as_ref())?;
            let field_pointer = pointer_at_offset(builder, destination, field.offset);
            store_value_to_storage(builder, field_pointer, value, field.layout.as_ref())?;
        }
    }
    Ok(())
}

fn load_raw_bits_limb(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
    layout: &NativeValueLayout,
    limb: usize,
) -> Result<Value, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            if limb != 0 {
                return Ok(builder.ins().iconst(types::I64, 0));
            }
            let value = materialize_scalar(builder, value)?;
            Ok(resize_integer_type_unsigned(
                builder,
                value,
                *scalar,
                types::I64,
            ))
        }
        NativeValueLayout::WideBits(wide) => {
            if limb >= wide.limb_count {
                return Ok(builder.ins().iconst(types::I64, 0));
            }
            let pointer = expect_address(value)?;
            Ok(builder.ins().load(
                types::I64,
                MemFlags::new(),
                pointer,
                (limb * std::mem::size_of::<u64>()) as i32,
            ))
        }
        _ => Err(CompilerError::InvalidFunction(
            "aggregate value used as bitvector storage".into(),
        )),
    }
}

fn bit_sign_condition(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<Value, CompilerError> {
    let bit_count = bits_bit_count(layout)?;
    if bit_count == 0 {
        return Ok(builder.ins().iconst(types::I8, 0));
    }
    let limb = load_raw_bits_limb(builder, value, layout, (bit_count - 1) / 64)?;
    let mask = 1u64 << ((bit_count - 1) % 64);
    let masked = builder.ins().band_imm(limb, mask as i64);
    Ok(builder.ins().icmp_imm(IntCC::NotEqual, masked, 0))
}

fn load_extended_bits_limb(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
    layout: &NativeValueLayout,
    limb: usize,
    signed: bool,
) -> Result<Value, CompilerError> {
    let bit_count = bits_bit_count(layout)?;
    let source_limbs = bits_limb_count(layout)?;
    let fill = if signed {
        let sign = bit_sign_condition(builder, value.clone(), layout)?;
        let zero = builder.ins().iconst(types::I64, 0);
        let ones = builder.ins().iconst(types::I64, -1);
        builder.ins().select(sign, ones, zero)
    } else {
        builder.ins().iconst(types::I64, 0)
    };
    if limb >= source_limbs {
        return Ok(fill);
    }
    let raw = load_raw_bits_limb(builder, value, layout, limb)?;
    if !signed || limb + 1 != source_limbs || bit_count % 64 == 0 {
        return Ok(raw);
    }
    let semantic_mask = (1u64 << (bit_count % 64)) - 1;
    let high_fill = builder.ins().band_imm(fill, !semantic_mask as i64);
    Ok(builder.ins().bor(raw, high_fill))
}

fn load_zero_window(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
    layout: &NativeValueLayout,
    start: usize,
) -> Result<Value, CompilerError> {
    let limb = start / 64;
    let shift = start % 64;
    let low = load_raw_bits_limb(builder, value.clone(), layout, limb)?;
    if shift == 0 {
        return Ok(low);
    }
    let high = load_raw_bits_limb(builder, value, layout, limb + 1)?;
    let low = builder.ins().ushr_imm(low, shift as i64);
    let high = builder.ins().ishl_imm(high, (64 - shift) as i64);
    Ok(builder.ins().bor(low, high))
}

fn store_wide_limb(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    wide: WideBitsLayout,
    limb: usize,
    value: Value,
) {
    let value = if limb + 1 == wide.limb_count && wide.bit_count % 64 != 0 {
        builder.ins().band_imm(value, wide.high_mask() as i64)
    } else {
        value
    };
    builder.ins().store(
        MemFlags::new(),
        value,
        destination,
        (limb * std::mem::size_of::<u64>()) as i32,
    );
}

fn load_wide_limb(builder: &mut FunctionBuilder<'_>, source: Value, limb: usize) -> Value {
    builder.ins().load(
        types::I64,
        MemFlags::new(),
        source,
        (limb * std::mem::size_of::<u64>()) as i32,
    )
}

fn lower_wide_resize(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    result_layout: WideBitsLayout,
    signed: bool,
) -> Result<(), CompilerError> {
    for limb in 0..result_layout.limb_count {
        let value = load_extended_bits_limb(builder, input.clone(), input_layout, limb, signed)?;
        store_wide_limb(builder, destination, result_layout, limb, value);
    }
    Ok(())
}

fn lower_wide_static_slice(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    start: usize,
    result_layout: WideBitsLayout,
) -> Result<(), CompilerError> {
    for limb in 0..result_layout.limb_count {
        let value = load_zero_window(builder, input.clone(), input_layout, start + limb * 64)?;
        store_wide_limb(builder, destination, result_layout, limb, value);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct DynamicBitOffset {
    low_bits: Value,
    in_bounds: Value,
}

/// Produces the low offset bits and an explicit range check for a dynamic bit
/// offset. Wide offsets are in range only when all limbs above the low limb are
/// zero.
fn lower_dynamic_bit_offset(
    builder: &mut FunctionBuilder<'_>,
    offset: ComputedValue,
    offset_layout: &NativeValueLayout,
    upper_bound: usize,
) -> Result<DynamicBitOffset, CompilerError> {
    let low_bits = load_raw_bits_limb(builder, offset.clone(), offset_layout, 0)?;
    let mut high_bits = builder.ins().iconst(types::I64, 0);
    for limb in 1..bits_limb_count(offset_layout)? {
        let next = load_raw_bits_limb(builder, offset.clone(), offset_layout, limb)?;
        high_bits = builder.ins().bor(high_bits, next);
    }
    let high_is_zero = builder.ins().icmp_imm(IntCC::Equal, high_bits, 0);
    let low_is_in_bounds =
        builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, low_bits, upper_bound as i64);
    Ok(DynamicBitOffset {
        low_bits,
        in_bounds: builder.ins().band(high_is_zero, low_is_in_bounds),
    })
}

/// Loads one dynamically selected input limb, returning zero when the limb or
/// the original bit offset is out of range.
fn load_dynamic_zero_limb(
    builder: &mut FunctionBuilder<'_>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    limb: Value,
    offset_in_bounds: Value,
) -> Result<Value, CompilerError> {
    load_dynamic_limb(builder, input, input_layout, limb, offset_in_bounds, None)
}

/// Load only from valid addresses, extending the top partial limb as well
/// as out-of-range limbs when an arithmetic shift supplies a sign fill.
fn load_dynamic_limb(
    builder: &mut FunctionBuilder<'_>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    limb: Value,
    offset_in_bounds: Value,
    sign_fill: Option<Value>,
) -> Result<Value, CompilerError> {
    let limb_count = bits_limb_count(input_layout)?;
    let limb_is_in_bounds =
        builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, limb, limb_count as i64);
    let valid = builder.ins().band(offset_in_bounds, limb_is_in_bounds);
    let raw = match input_layout {
        NativeValueLayout::Scalar(_) => load_raw_bits_limb(builder, input, input_layout, 0)?,
        NativeValueLayout::WideBits(_) => {
            let zero = builder.ins().iconst(types::I64, 0);
            let safe_limb = builder.ins().select(limb_is_in_bounds, limb, zero);
            let pointer = expect_address(input)?;
            let pointer_type = builder.func.dfg.value_type(pointer);
            let safe_limb = if pointer_type == types::I64 {
                safe_limb
            } else {
                builder.ins().ireduce(pointer_type, safe_limb)
            };
            let pointer = array_element_pointer_from_address_index(builder, pointer, safe_limb, 8);
            builder.ins().load(types::I64, MemFlags::new(), pointer, 0)
        }
        _ => {
            return Err(CompilerError::InvalidFunction(
                "dynamic limb input is not bits-typed".into(),
            ));
        }
    };
    let fill = sign_fill.unwrap_or_else(|| builder.ins().iconst(types::I64, 0));
    let raw = if let (Some(sign), NativeValueLayout::WideBits(wide)) = (sign_fill, input_layout)
        && !wide.bit_count.is_multiple_of(LIMB_BITS)
    {
        let last = builder
            .ins()
            .icmp_imm(IntCC::Equal, limb, (limb_count - 1) as i64);
        let padding = builder.ins().band_imm(sign, !wide.high_mask() as i64);
        let extended = builder.ins().bor(raw, padding);
        builder.ins().select(last, extended, raw)
    } else {
        raw
    };
    Ok(builder.ins().select(valid, raw, fill))
}

/// Shift the update and its write mask together. Each destination word gets
/// the low part of one update word and the spill from the preceding word.
fn lower_wide_bit_slice_update(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    input: Value,
    layout: WideBitsLayout,
    offset: DynamicBitOffset,
    update: ComputedValue,
    update_layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    let width = bits_bit_count(update_layout)?;
    let full_words = (width / LIMB_BITS) as i64;
    let first = builder
        .ins()
        .ushr_imm(offset.low_bits, i64::from(LIMB_SHIFT));
    let shift = builder
        .ins()
        .band_imm(offset.low_bits, (LIMB_BITS - 1) as i64);
    let aligned = builder.ins().icmp_imm(IntCC::Equal, shift, 0);
    let spill_shift = builder.ins().irsub_imm(shift, LIMB_BITS as i64);
    let zero = builder.ins().iconst(types::I64, 0);
    let ones = builder.ins().iconst(types::I64, -1);
    let tail = builder
        .ins()
        .iconst(types::I64, ((1u64 << (width % LIMB_BITS)) - 1) as i64);
    let mut spill = zero;
    let mut spill_mask = zero;
    for i in 0..layout.limb_count {
        // Indices before the first word wrap to a large unsigned value.
        let index = builder.ins().irsub_imm(first, i as i64);
        let word = load_dynamic_zero_limb(
            builder,
            update.clone(),
            update_layout,
            index,
            offset.in_bounds,
        )?;
        // The update covers full words and at most one partial word.
        let full = builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, index, full_words);
        let last = builder.ins().icmp_imm(IntCC::Equal, index, full_words);
        let mask = builder.ins().select(last, tail, zero);
        let mask = builder.ins().select(full, ones, mask);
        let mask = builder.ins().select(offset.in_bounds, mask, zero);

        let data = builder.ins().ishl(word, shift);
        let write = builder.ins().ishl(mask, shift);
        let data = builder.ins().bor(data, spill);
        let write = builder.ins().bor(write, spill_mask);
        let old = load_wide_limb(builder, input, i);
        let merged = builder.ins().bitselect(write, data, old);
        store_wide_limb(builder, destination, layout, i, merged);

        // A shift by LIMB_BITS wraps to zero in Cranelift. An aligned
        // update must leave no spill for the next word.
        let high = builder.ins().ushr(word, spill_shift);
        let high_mask = builder.ins().ushr(mask, spill_shift);
        spill = builder.ins().select(aligned, zero, high);
        spill_mask = builder.ins().select(aligned, zero, high_mask);
    }
    Ok(())
}

/// Emits one dynamic zero-filled 64-bit window from a bits value.
fn lower_dynamic_zero_window(
    builder: &mut FunctionBuilder<'_>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    offset: DynamicBitOffset,
    output_limb: usize,
) -> Result<Value, CompilerError> {
    let source_limb = builder.ins().ushr_imm(offset.low_bits, 6);
    let source_limb = if output_limb == 0 {
        source_limb
    } else {
        builder.ins().iadd_imm(source_limb, output_limb as i64)
    };
    let low = load_dynamic_zero_limb(
        builder,
        input.clone(),
        input_layout,
        source_limb,
        offset.in_bounds,
    )?;
    let high_limb = builder.ins().iadd_imm(source_limb, 1);
    let high = load_dynamic_zero_limb(builder, input, input_layout, high_limb, offset.in_bounds)?;
    let shift = builder.ins().band_imm(offset.low_bits, 63);
    let low = builder.ins().ushr(low, shift);
    let high_shift = builder.ins().irsub_imm(shift, 64);
    let high = builder.ins().ishl(high, high_shift);
    let shift_is_zero = builder.ins().icmp_imm(IntCC::Equal, shift, 0);
    let zero = builder.ins().iconst(types::I64, 0);
    let high = builder.ins().select(shift_is_zero, zero, high);
    Ok(builder.ins().bor(low, high))
}

/// Emit words from least to most significant, returning scalars in registers
/// and writing wide results straight to their final storage. Only wide results
/// need an address.
fn lower_bits_from_limbs<'a>(
    builder: &mut FunctionBuilder<'a>,
    layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
    mut word: impl FnMut(&mut FunctionBuilder<'a>, usize) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let raw = word(builder, 0)?;
            let value = if scalar.clif_type() == types::I64 {
                raw
            } else {
                builder.ins().ireduce(scalar.clif_type(), raw)
            };
            Ok(ComputedValue::Scalar(mask_value(builder, value, *scalar)))
        }
        NativeValueLayout::WideBits(wide) => {
            let destination = destination(builder)?;
            for limb in 0..wide.limb_count {
                let value = word(builder, limb)?;
                store_wide_limb(builder, destination, *wide, limb, value);
            }
            Ok(ComputedValue::Address(destination))
        }
        _ => Err(CompilerError::InvalidFunction(
            "expected a bits result".into(),
        )),
    }
}

/// Read a zero-padded window starting at the dynamic bit offset.
fn lower_direct_dynamic_bit_slice<'a>(
    builder: &mut FunctionBuilder<'a>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    start: ComputedValue,
    start_layout: &NativeValueLayout,
    result_layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let offset =
        lower_dynamic_bit_offset(builder, start, start_layout, bits_bit_count(input_layout)?)?;
    lower_bits_from_limbs(builder, result_layout, destination, |builder, limb| {
        lower_dynamic_zero_window(builder, input.clone(), input_layout, offset, limb)
    })
}

/// Set the selected bit in its destination word when the index is in range.
fn lower_direct_decode<'a>(
    builder: &mut FunctionBuilder<'a>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    result_layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let offset =
        lower_dynamic_bit_offset(builder, input, input_layout, bits_bit_count(result_layout)?)?;
    let shift = builder.ins().band_imm(offset.low_bits, 63);
    let one = builder.ins().iconst(types::I64, 1);
    let shifted_one = builder.ins().ishl(one, shift);
    let target_limb = builder.ins().ushr_imm(offset.low_bits, 6);
    let zero = builder.ins().iconst(types::I64, 0);
    lower_bits_from_limbs(builder, result_layout, destination, |builder, limb| {
        let selected = if is_wide_bits(result_layout) {
            let matches_limb = builder
                .ins()
                .icmp_imm(IntCC::Equal, target_limb, limb as i64);
            builder.ins().band(offset.in_bounds, matches_limb)
        } else {
            offset.in_bounds
        };
        Ok(builder.ins().select(selected, shifted_one, zero))
    })
}

/// Isolate the lowest or highest set bit of a 64-bit word.
fn isolate_priority_bit(builder: &mut FunctionBuilder<'_>, word: Value, lsb_prio: bool) -> Value {
    let mask = if lsb_prio {
        // x & -x isolates the lowest set bit.
        builder.ins().ineg(word)
    } else {
        // Move the top bit down to the first one. For zero, the final
        // AND clears the mask regardless of CLIF shift-count masking.
        let top = builder.ins().iconst(types::I64, i64::MIN);
        let leading = builder.ins().clz(word);
        builder.ins().ushr(top, leading)
    };
    builder.ins().band(word, mask)
}

/// Isolate one bit per limb, allowing only the first nonzero limb in priority
/// order to contribute. The extra output bit reports an all-zero input.
fn lower_wide_one_hot(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    result_layout: WideBitsLayout,
    lsb_prio: bool,
) -> Result<(), CompilerError> {
    let input_bits = bits_bit_count(input_layout)?;
    let limbs = input_bits.div_ceil(64);
    let last_limb = result_layout.limb_count - 1;
    let zero = builder.ins().iconst(types::I64, 0);
    let mut seen = zero;
    let mut high = zero;
    for i in 0..limbs {
        let limb = if lsb_prio { i } else { limbs - 1 - i };
        let word = load_raw_bits_limb(builder, input.clone(), input_layout, limb)?;
        let isolated = isolate_priority_bit(builder, word, lsb_prio);
        let first = builder.ins().icmp_imm(IntCC::Equal, seen, 0);
        let selected = builder.ins().select(first, isolated, zero);
        seen = builder.ins().bor(seen, word);
        if limb == last_limb {
            high = selected;
        } else {
            store_wide_limb(builder, destination, result_layout, limb, selected);
        }
    }

    // The sentinel shares the high result limb with data unless the input
    // fills a whole number of limbs, in which case high is still zero.
    let empty = builder.ins().icmp_imm(IntCC::Equal, seen, 0);
    let sentinel = builder
        .ins()
        .iconst(types::I64, (1u64 << (input_bits % 64)) as i64);
    let last = builder.ins().select(empty, sentinel, high);
    store_wide_limb(builder, destination, result_layout, last_limb, last);
    Ok(())
}

fn lower_wide_bitwise_unop(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    result_layout: WideBitsLayout,
    op: Unop,
) -> Result<(), CompilerError> {
    match op {
        Unop::Not => {
            for limb in 0..result_layout.limb_count {
                let input = load_raw_bits_limb(builder, input.clone(), input_layout, limb)?;
                let output = builder.ins().bnot(input);
                store_wide_limb(builder, destination, result_layout, limb, output);
            }
        }
        Unop::Neg => {
            let mut carry = builder.ins().iconst(types::I64, 1);
            for limb in 0..result_layout.limb_count {
                let input = load_raw_bits_limb(builder, input.clone(), input_layout, limb)?;
                let inverted = builder.ins().bnot(input);
                let sum = builder.ins().iadd(inverted, carry);
                let overflow = builder.ins().icmp(IntCC::UnsignedLessThan, sum, inverted);
                carry = builder.ins().uextend(types::I64, overflow);
                store_wide_limb(builder, destination, result_layout, limb, sum);
            }
        }
        Unop::Reverse => {
            let padding = result_layout.limb_count * 64 - result_layout.bit_count;
            for limb in 0..result_layout.limb_count {
                let source_limb = result_layout.limb_count - limb - 1;
                let source = load_raw_bits_limb(builder, input.clone(), input_layout, source_limb)?;
                let reversed = builder.ins().bitrev(source);
                let output = if padding == 0 {
                    reversed
                } else {
                    let low = builder.ins().ushr_imm(reversed, padding as i64);
                    let next = if source_limb == 0 {
                        builder.ins().iconst(types::I64, 0)
                    } else {
                        let adjacent = load_raw_bits_limb(
                            builder,
                            input.clone(),
                            input_layout,
                            source_limb - 1,
                        )?;
                        builder.ins().bitrev(adjacent)
                    };
                    let high = builder.ins().ishl_imm(next, (64 - padding) as i64);
                    builder.ins().bor(low, high)
                };
                store_wide_limb(builder, destination, result_layout, limb, output);
            }
        }
        Unop::Identity | Unop::OrReduce | Unop::AndReduce | Unop::XorReduce => {
            return Err(CompilerError::InvalidFunction(
                "unexpected wide stored unary operation".into(),
            ));
        }
    }
    Ok(())
}

fn lower_wide_reduction(
    builder: &mut FunctionBuilder<'_>,
    input: ComputedValue,
    input_layout: WideBitsLayout,
    op: Unop,
) -> Value {
    let mut combined = match op {
        Unop::AndReduce => builder.ins().iconst(types::I64, -1),
        _ => builder.ins().iconst(types::I64, 0),
    };
    for limb in 0..input_layout.limb_count {
        let mut value = load_wide_limb(builder, expect_address(input.clone()).unwrap(), limb);
        if op == Unop::AndReduce
            && limb + 1 == input_layout.limb_count
            && input_layout.bit_count % 64 != 0
        {
            let padding_ones = builder
                .ins()
                .iconst(types::I64, !input_layout.high_mask() as i64);
            value = builder.ins().bor(value, padding_ones);
        }
        combined = match op {
            Unop::OrReduce => builder.ins().bor(combined, value),
            Unop::AndReduce => builder.ins().band(combined, value),
            Unop::XorReduce => builder.ins().bxor(combined, value),
            _ => unreachable!("reduction operation"),
        };
    }
    match op {
        Unop::OrReduce => builder.ins().icmp_imm(IntCC::NotEqual, combined, 0),
        Unop::AndReduce => builder.ins().icmp_imm(IntCC::Equal, combined, -1),
        Unop::XorReduce => {
            let population = builder.ins().popcnt(combined);
            let parity = builder.ins().band_imm(population, 1);
            builder.ins().ireduce(types::I8, parity)
        }
        _ => unreachable!("reduction operation"),
    }
}

fn lower_wide_nary(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    args: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: WideBitsLayout,
    op: NaryOp,
) -> Result<(), CompilerError> {
    let Some((first, rest)) = args.split_first() else {
        return Err(CompilerError::UnsupportedNode(
            "wide n-ary operation requires an operand".into(),
        ));
    };
    for limb in 0..layout.limb_count {
        let mut result = load_wide_limb(
            builder,
            expect_address(computed_value_for(values, *first)?)?,
            limb,
        );
        for arg in rest {
            let rhs = load_wide_limb(
                builder,
                expect_address(computed_value_for(values, *arg)?)?,
                limb,
            );
            result = match op {
                NaryOp::And | NaryOp::Nand => builder.ins().band(result, rhs),
                NaryOp::Or | NaryOp::Nor => builder.ins().bor(result, rhs),
                NaryOp::Xor => builder.ins().bxor(result, rhs),
                NaryOp::Concat => unreachable!("concat has a dedicated wide lowering"),
            };
        }
        if matches!(op, NaryOp::Nand | NaryOp::Nor) {
            result = builder.ins().bnot(result);
        }
        store_wide_limb(builder, destination, layout, limb, result);
    }
    Ok(())
}

/// Multiply modulo the result width. A pair of scalar inputs only needs
/// the low and high halves of one machine multiply. For wider inputs the
/// two cross products contribute only their low halves to the high limb.
#[allow(clippy::too_many_arguments)]
fn lower_limb_multiply<'a>(
    builder: &mut FunctionBuilder<'a>,
    lhs: ComputedValue,
    lhs_layout: &NativeValueLayout,
    rhs: ComputedValue,
    rhs_layout: &NativeValueLayout,
    signed: bool,
    result_layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let a = load_extended_bits_limb(builder, lhs.clone(), lhs_layout, 0, signed)?;
    let b = load_extended_bits_limb(builder, rhs.clone(), rhs_layout, 0, signed)?;
    lower_bits_from_limbs(builder, result_layout, destination, |builder, limb| {
        if limb == 0 {
            return Ok(builder.ins().imul(a, b));
        }
        debug_assert_eq!(limb, 1);
        if signed && !is_wide_bits(lhs_layout) && !is_wide_bits(rhs_layout) {
            return Ok(builder.ins().smulhi(a, b));
        }
        // In base 2^64 the low digits are unsigned even for signed operands.
        // Sign extension is already present in the high digits.
        let mut high = builder.ins().umulhi(a, b);
        for (value, layout, other) in [(&lhs, lhs_layout, b), (&rhs, rhs_layout, a)] {
            if signed || is_wide_bits(layout) {
                let digit = load_extended_bits_limb(builder, value.clone(), layout, 1, signed)?;
                let cross = builder.ins().imul(digit, other);
                high = builder.ins().iadd(high, cross);
            }
        }
        Ok(high)
    })
}

fn lower_wide_add_sub(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    lhs: ComputedValue,
    rhs: ComputedValue,
    layout: WideBitsLayout,
    subtract: bool,
) -> Result<(), CompilerError> {
    let lhs = expect_address(lhs)?;
    let rhs = expect_address(rhs)?;
    let mut carry_or_borrow = builder.ins().iconst(types::I64, 0);
    for limb in 0..layout.limb_count {
        let lhs_limb = load_wide_limb(builder, lhs, limb);
        let rhs_limb = load_wide_limb(builder, rhs, limb);
        let partial = if subtract {
            builder.ins().isub(lhs_limb, rhs_limb)
        } else {
            builder.ins().iadd(lhs_limb, rhs_limb)
        };
        let first_flag = if subtract {
            builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, lhs_limb, rhs_limb)
        } else {
            builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, partial, lhs_limb)
        };
        let result = if subtract {
            builder.ins().isub(partial, carry_or_borrow)
        } else {
            builder.ins().iadd(partial, carry_or_borrow)
        };
        let second_flag = if subtract {
            builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, partial, carry_or_borrow)
        } else {
            builder.ins().icmp(IntCC::UnsignedLessThan, result, partial)
        };
        let combined = builder.ins().bor(first_flag, second_flag);
        carry_or_borrow = builder.ins().uextend(types::I64, combined);
        store_wide_limb(builder, destination, layout, limb, result);
    }
    Ok(())
}

fn lower_wide_ext_carry_out(
    builder: &mut FunctionBuilder<'_>,
    lhs: ComputedValue,
    rhs: ComputedValue,
    c_in: Value,
    c_in_layout: ScalarLayout,
    layout: WideBitsLayout,
) -> Result<Value, CompilerError> {
    let lhs = expect_address(lhs)?;
    let rhs = expect_address(rhs)?;
    let mut carry = resize_integer_type_unsigned(builder, c_in, c_in_layout, types::I64);
    for limb in 0..layout.limb_count {
        let lhs_limb = load_wide_limb(builder, lhs, limb);
        let rhs_limb = load_wide_limb(builder, rhs, limb);
        let partial = builder.ins().iadd(lhs_limb, rhs_limb);
        let partial_carry = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, partial, lhs_limb);
        let sum = builder.ins().iadd(partial, carry);
        let input_carry = builder.ins().icmp(IntCC::UnsignedLessThan, sum, partial);
        if limb + 1 == layout.limb_count && layout.bit_count % 64 != 0 {
            let semantic_carry_mask = 1u64 << (layout.bit_count % 64);
            let semantic_carry = builder.ins().band_imm(sum, semantic_carry_mask as i64);
            return Ok(builder.ins().icmp_imm(IntCC::NotEqual, semantic_carry, 0));
        }
        let next_carry = builder.ins().bor(partial_carry, input_carry);
        carry = builder.ins().uextend(types::I64, next_carry);
    }
    Ok(builder.ins().ireduce(types::I8, carry))
}

fn lower_wide_unsigned_compare(
    builder: &mut FunctionBuilder<'_>,
    lhs: ComputedValue,
    rhs: ComputedValue,
    layout: WideBitsLayout,
    condition: IntCC,
) -> Result<Value, CompilerError> {
    let lhs = expect_address(lhs)?;
    let rhs = expect_address(rhs)?;
    let mut equal = builder.ins().iconst(types::I8, 1);
    let initial = matches!(
        condition,
        IntCC::UnsignedGreaterThanOrEqual | IntCC::UnsignedLessThanOrEqual
    );
    let mut result = builder.ins().iconst(types::I8, i64::from(initial));
    for limb in (0..layout.limb_count).rev() {
        let lhs_limb = load_wide_limb(builder, lhs, limb);
        let rhs_limb = load_wide_limb(builder, rhs, limb);
        let comparison = builder.ins().icmp(condition, lhs_limb, rhs_limb);
        result = builder.ins().select(equal, comparison, result);
        let limb_equal = builder.ins().icmp(IntCC::Equal, lhs_limb, rhs_limb);
        equal = builder.ins().band(equal, limb_equal);
    }
    Ok(result)
}

fn lower_wide_comparison(
    builder: &mut FunctionBuilder<'_>,
    lhs: ComputedValue,
    rhs: ComputedValue,
    layout: WideBitsLayout,
    op: Binop,
) -> Result<Value, CompilerError> {
    if matches!(op, Binop::Eq | Binop::Ne) {
        let equal = lower_value_equality(builder, lhs, rhs, &NativeValueLayout::WideBits(layout))?;
        return Ok(if op == Binop::Eq {
            equal
        } else {
            builder.ins().icmp_imm(IntCC::Equal, equal, 0)
        });
    }
    let unsigned_condition = match op {
        Binop::Ugt | Binop::Sgt => IntCC::UnsignedGreaterThan,
        Binop::Uge | Binop::Sge => IntCC::UnsignedGreaterThanOrEqual,
        Binop::Ult | Binop::Slt => IntCC::UnsignedLessThan,
        Binop::Ule | Binop::Sle => IntCC::UnsignedLessThanOrEqual,
        _ => {
            return Err(CompilerError::InvalidFunction(
                "non-comparison passed to wide comparison lowering".into(),
            ));
        }
    };
    let unsigned = lower_wide_unsigned_compare(
        builder,
        lhs.clone(),
        rhs.clone(),
        layout,
        unsigned_condition,
    )?;
    if matches!(op, Binop::Ugt | Binop::Uge | Binop::Ult | Binop::Ule) {
        return Ok(unsigned);
    }
    let lhs_sign = bit_sign_condition(builder, lhs, &NativeValueLayout::WideBits(layout))?;
    let rhs_sign = bit_sign_condition(builder, rhs, &NativeValueLayout::WideBits(layout))?;
    let signs_differ = builder.ins().bxor(lhs_sign, rhs_sign);
    let signed_if_different = match op {
        Binop::Slt | Binop::Sle => lhs_sign,
        Binop::Sgt | Binop::Sge => rhs_sign,
        _ => unreachable!("signed operation"),
    };
    Ok(builder
        .ins()
        .select(signs_differ, signed_if_different, unsigned))
}

/// Assemble each concat limb from low to high in SSA, storing it only once.
fn lower_wide_concat(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    args: &[NodeRef],
    values: &[Option<ComputedValue>],
    result_layout: WideBitsLayout,
) -> Result<(), CompilerError> {
    let zero = builder.ins().iconst(types::I64, 0);
    let mut partial = zero;
    let mut offset = 0usize;
    for &arg in args.iter().rev() {
        let node = function.get_node(arg);
        let arg_layout = NativeValueLayout::from_type(&node.ty)?;
        let arg_width = bits_bit_count(&arg_layout)?;
        if arg_width == 0 {
            continue;
        }
        if matches!(&node.payload, NodePayload::Literal(v) if v.bits_equals_u64_value(0)) {
            // Padding can complete a partial limb and fill further limbs.
            let end = offset + arg_width;
            for limb in offset / LIMB_BITS..end / LIMB_BITS {
                store_wide_limb(builder, destination, result_layout, limb, partial);
                partial = zero;
            }
            offset = end;
            continue;
        }
        let arg_value = computed_value_for(values, arg)?;
        for source_limb in 0..arg_width.div_ceil(LIMB_BITS) {
            let value = load_raw_bits_limb(builder, arg_value.clone(), &arg_layout, source_limb)?;
            let shift = offset % LIMB_BITS;
            let width = (arg_width - source_limb * LIMB_BITS).min(LIMB_BITS);
            partial = if shift == 0 {
                value
            } else {
                let low = builder.ins().ishl_imm(value, shift as i64);
                builder.ins().bor(partial, low)
            };
            if shift + width >= LIMB_BITS {
                let limb = offset / LIMB_BITS;
                store_wide_limb(builder, destination, result_layout, limb, partial);
                // Only a straddling source limb has a high part to carry.
                partial = if shift + width > LIMB_BITS {
                    builder.ins().ushr_imm(value, (LIMB_BITS - shift) as i64)
                } else {
                    zero
                };
            }
            offset += width;
        }
    }
    if offset != result_layout.bit_count {
        return Err(CompilerError::InvalidFunction(
            "concat operands do not fill wide result type".into(),
        ));
    }
    if !offset.is_multiple_of(LIMB_BITS) {
        let limb = offset / LIMB_BITS;
        store_wide_limb(builder, destination, result_layout, limb, partial);
    }
    Ok(())
}

fn lower_wide_ext_nary_add(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    terms: &[ir::ExtNaryAddTerm],
    values: &[Option<ComputedValue>],
    result_layout: WideBitsLayout,
) -> Result<(), CompilerError> {
    write_zero_value_to_storage(
        builder,
        destination,
        &NativeValueLayout::WideBits(result_layout),
    )?;
    for term in terms {
        let operand_layout = NativeValueLayout::from_type(&function.get_node(term.operand).ty)?;
        let operand = computed_value_for(values, term.operand)?;
        let mut carry_or_borrow = builder.ins().iconst(types::I64, 0);
        for limb in 0..result_layout.limb_count {
            let current = load_wide_limb(builder, destination, limb);
            let contribution = load_extended_bits_limb(
                builder,
                operand.clone(),
                &operand_layout,
                limb,
                term.signed,
            )?;
            let partial = if term.negated {
                builder.ins().isub(current, contribution)
            } else {
                builder.ins().iadd(current, contribution)
            };
            let first_flag = if term.negated {
                builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, current, contribution)
            } else {
                builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, partial, current)
            };
            let result = if term.negated {
                builder.ins().isub(partial, carry_or_borrow)
            } else {
                builder.ins().iadd(partial, carry_or_borrow)
            };
            let second_flag = if term.negated {
                builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, partial, carry_or_borrow)
            } else {
                builder.ins().icmp(IntCC::UnsignedLessThan, result, partial)
            };
            let flag = builder.ins().bor(first_flag, second_flag);
            carry_or_borrow = builder.ins().uextend(types::I64, flag);
            store_wide_limb(builder, destination, result_layout, limb, result);
        }
    }
    Ok(())
}

fn lower_mixed_ext_nary_add(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    terms: &[ir::ExtNaryAddTerm],
    values: &mut [Option<ComputedValue>],
    result_layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    let mut result = builder.ins().iconst(result_layout.clif_type(), 0);
    for term in terms {
        let operand_layout = NativeValueLayout::from_type(&function.get_node(term.operand).ty)?;
        let resized = match operand_layout {
            NativeValueLayout::Scalar(term_layout) => {
                let value = scalar_value_for(builder, values, term.operand)?;
                if term.signed {
                    let signed = signed_value(builder, value, term_layout);
                    resize_signed(builder, signed, term_layout, result_layout)
                } else {
                    resize_unsigned(builder, value, term_layout, result_layout)
                }
            }
            NativeValueLayout::WideBits(_) => {
                let operand = computed_value_for(values, term.operand)?;
                let raw = load_raw_bits_limb(builder, operand, &operand_layout, 0)?;
                if result_layout.clif_type() == types::I64 {
                    raw
                } else {
                    builder.ins().ireduce(result_layout.clif_type(), raw)
                }
            }
            _ => {
                return Err(CompilerError::InvalidFunction(
                    "ext_nary_add term is not bits-typed".into(),
                ));
            }
        };
        let contribution = if term.negated {
            builder.ins().ineg(resized)
        } else {
            resized
        };
        result = builder.ins().iadd(result, contribution);
    }
    Ok(mask_value(builder, result, result_layout))
}

fn lower_nary(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    op: NaryOp,
    args: &[NodeRef],
    values: &mut [Option<ComputedValue>],
    layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    if matches!(op, NaryOp::Concat) {
        return lower_concat(builder, function, node, args, values, layout);
    }
    let Some((first, rest)) = args.split_first() else {
        return Err(unsupported_node(node));
    };
    let mut result = scalar_value_for(builder, values, *first)?;
    for arg in rest {
        let rhs = scalar_value_for(builder, values, *arg)?;
        result = match op {
            NaryOp::And | NaryOp::Nand => builder.ins().band(result, rhs),
            NaryOp::Or | NaryOp::Nor => builder.ins().bor(result, rhs),
            NaryOp::Xor => builder.ins().bxor(result, rhs),
            NaryOp::Concat => unreachable!("concat is handled before bitwise reduction"),
        };
    }
    // AND, OR and XOR preserve zero padding. Only inversion sets those bits.
    if matches!(op, NaryOp::Nand | NaryOp::Nor) {
        let inverted = builder.ins().bnot(result);
        result = mask_value(builder, inverted, layout);
    }
    Ok(result)
}

/// Share comparison semantics between the scalar and bit-sliced emitters.
fn comparison(op: Binop) -> Option<IntCC> {
    Some(match op {
        Binop::Eq => IntCC::Equal,
        Binop::Ne => IntCC::NotEqual,
        Binop::Slt => IntCC::SignedLessThan,
        Binop::Sle => IntCC::SignedLessThanOrEqual,
        Binop::Sgt => IntCC::SignedGreaterThan,
        Binop::Sge => IntCC::SignedGreaterThanOrEqual,
        Binop::Ult => IntCC::UnsignedLessThan,
        Binop::Ule => IntCC::UnsignedLessThanOrEqual,
        Binop::Ugt => IntCC::UnsignedGreaterThan,
        Binop::Uge => IntCC::UnsignedGreaterThanOrEqual,
        _ => return None,
    })
}

fn lower_binop(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    op: Binop,
    lhs: NodeRef,
    rhs: NodeRef,
    values: &mut [Option<ComputedValue>],
    layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    let lhs_layout = ScalarLayout::from_type(&function.get_node(lhs).ty)?;
    let rhs_layout = ScalarLayout::from_type(&function.get_node(rhs).ty)?;
    let lhs_value = scalar_value_for(builder, values, lhs)?;
    let rhs_value = scalar_value_for(builder, values, rhs)?;
    let raw = match op {
        Binop::Add => builder.ins().iadd(lhs_value, rhs_value),
        Binop::Sub => builder.ins().isub(lhs_value, rhs_value),
        Binop::Umul => {
            let lhs_value = resize_unsigned(builder, lhs_value, lhs_layout, layout);
            let rhs_value = resize_unsigned(builder, rhs_value, rhs_layout, layout);
            builder.ins().imul(lhs_value, rhs_value)
        }
        Binop::Smul => {
            let lhs_value = signed_value(builder, lhs_value, lhs_layout);
            let rhs_value = signed_value(builder, rhs_value, rhs_layout);
            let lhs_value = resize_signed(builder, lhs_value, lhs_layout, layout);
            let rhs_value = resize_signed(builder, rhs_value, rhs_layout, layout);
            builder.ins().imul(lhs_value, rhs_value)
        }
        Binop::Shll => lower_shift(builder, lhs_value, rhs_value, lhs_layout, rhs_layout, op),
        Binop::Shrl | Binop::Shra => {
            lower_shift(builder, lhs_value, rhs_value, lhs_layout, rhs_layout, op)
        }
        Binop::Udiv | Binop::Umod | Binop::Sdiv | Binop::Smod => {
            lower_divmod(builder, lhs_value, rhs_value, lhs_layout, op)
        }
        _ => {
            let cc = comparison(op).ok_or_else(|| unsupported_node(node))?;
            // Equality and unsigned comparisons can use the stored bits.
            // Signed comparisons need the PIR sign bit extended through
            // the native carrier, e.g. from bit 12 to bit 15 for bits[13].
            if cc == cc.unsigned() {
                builder.ins().icmp(cc, lhs_value, rhs_value)
            } else {
                let lhs = signed_value(builder, lhs_value, lhs_layout);
                let rhs = signed_value(builder, rhs_value, rhs_layout);
                builder.ins().icmp(cc, lhs, rhs)
            }
        }
    };
    Ok(mask_value(builder, raw, layout))
}

fn lower_shift(
    builder: &mut FunctionBuilder<'_>,
    lhs: Value,
    rhs: Value,
    lhs_layout: ScalarLayout,
    rhs_layout: ScalarLayout,
    op: Binop,
) -> Value {
    if lhs_layout.bit_count == 0 {
        return builder.ins().iconst(lhs_layout.clif_type(), 0);
    }
    let out_of_bounds = builder.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        rhs,
        lhs_layout.bit_count as i64,
    );
    let shift = resize_unsigned(builder, rhs, rhs_layout, lhs_layout);
    match op {
        Binop::Shll => {
            let shifted = builder.ins().ishl(lhs, shift);
            let zero = builder.ins().iconst(lhs_layout.clif_type(), 0);
            builder.ins().select(out_of_bounds, zero, shifted)
        }
        Binop::Shrl => {
            let shifted = builder.ins().ushr(lhs, shift);
            let zero = builder.ins().iconst(lhs_layout.clif_type(), 0);
            builder.ins().select(out_of_bounds, zero, shifted)
        }
        Binop::Shra => {
            let signed = signed_value(builder, lhs, lhs_layout);
            let shifted = builder.ins().sshr(signed, shift);
            let fill = builder
                .ins()
                .sshr_imm(signed, (lhs_layout.bit_count - 1) as i64);
            builder.ins().select(out_of_bounds, fill, shifted)
        }
        _ => unreachable!("lower_shift is called only for shift operations"),
    }
}

/// Lowers division and remainder while avoiding Cranelift traps for XLS-defined
/// divide-by-zero and signed-overflow cases.
fn lower_divmod(
    builder: &mut FunctionBuilder<'_>,
    lhs: Value,
    rhs: Value,
    layout: ScalarLayout,
    op: Binop,
) -> Value {
    if layout.bit_count == 0 {
        return builder.ins().iconst(layout.clif_type(), 0);
    }
    let zero = builder.ins().iconst(layout.clif_type(), 0);
    let one = builder.ins().iconst(layout.clif_type(), 1);
    let divisor_is_zero = builder.ins().icmp_imm(IntCC::Equal, rhs, 0);
    match op {
        Binop::Udiv | Binop::Umod => {
            let safe_rhs = builder.ins().select(divisor_is_zero, one, rhs);
            let computed = if op == Binop::Udiv {
                builder.ins().udiv(lhs, safe_rhs)
            } else {
                builder.ins().urem(lhs, safe_rhs)
            };
            let exceptional = if op == Binop::Udiv {
                builder
                    .ins()
                    .iconst(layout.clif_type(), layout.mask() as i64)
            } else {
                zero
            };
            builder.ins().select(divisor_is_zero, exceptional, computed)
        }
        Binop::Sdiv | Binop::Smod => {
            let signed_lhs = signed_value(builder, lhs, layout);
            let signed_rhs = signed_value(builder, rhs, layout);
            let minimum = builder
                .ins()
                .iconst(layout.clif_type(), (1u64 << (layout.bit_count - 1)) as i64);
            let negative_one = builder
                .ins()
                .iconst(layout.clif_type(), layout.mask() as i64);
            let lhs_is_minimum = builder.ins().icmp(IntCC::Equal, lhs, minimum);
            let rhs_is_negative_one = builder.ins().icmp(IntCC::Equal, rhs, negative_one);
            let signed_overflow = builder.ins().band(lhs_is_minimum, rhs_is_negative_one);
            let exceptional = builder.ins().bor(divisor_is_zero, signed_overflow);
            let safe_rhs = builder.ins().select(exceptional, one, signed_rhs);
            let computed = if op == Binop::Sdiv {
                builder.ins().sdiv(signed_lhs, safe_rhs)
            } else {
                builder.ins().srem(signed_lhs, safe_rhs)
            };
            if op == Binop::Smod {
                builder.ins().select(exceptional, zero, computed)
            } else {
                let sign_is_negative = builder.ins().icmp_imm(IntCC::SignedLessThan, signed_lhs, 0);
                let maximum = builder.ins().iconst(
                    layout.clif_type(),
                    ((1u64 << (layout.bit_count - 1)) - 1) as i64,
                );
                let div_by_zero_result = builder.ins().select(sign_is_negative, minimum, maximum);
                let exceptional_result =
                    builder
                        .ins()
                        .select(signed_overflow, minimum, div_by_zero_result);
                builder
                    .ins()
                    .select(exceptional, exceptional_result, computed)
            }
        }
        _ => unreachable!("lower_divmod is called only for division/remainder operations"),
    }
}

/// Lowers a scalar concatenation into extension, shifting, and or-ing.
fn lower_concat(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    args: &[NodeRef],
    values: &mut [Option<ComputedValue>],
    layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    let mut remaining_width = layout.bit_count;
    let mut result = builder.ins().iconst(layout.clif_type(), 0);
    for arg in args {
        let arg_layout = ScalarLayout::from_type(&function.get_node(*arg).ty)?;
        remaining_width = remaining_width
            .checked_sub(arg_layout.bit_count)
            .ok_or_else(|| {
                CompilerError::InvalidFunction(format!("concat width overflow at {}", node.text_id))
            })?;
        let arg = scalar_value_for(builder, values, *arg)?;
        let extended = resize_unsigned(builder, arg, arg_layout, layout);
        let positioned = if remaining_width == 0 {
            extended
        } else {
            builder.ins().ishl_imm(extended, remaining_width as i64)
        };
        result = builder.ins().bor(result, positioned);
    }
    if remaining_width != 0 {
        return Err(CompilerError::InvalidFunction(format!(
            "concat operands do not fill result type at {}",
            node.text_id
        )));
    }
    // The zero-padded operands occupy exactly the declared result bits.
    Ok(result)
}

/// Lowers a zero-filled dynamic bit slice without allowing a backend overshift.
fn lower_dynamic_bit_slice(
    builder: &mut FunctionBuilder<'_>,
    arg: Value,
    arg_layout: ScalarLayout,
    start: Value,
    start_layout: ScalarLayout,
    result_layout: ScalarLayout,
) -> Value {
    let out_of_bounds = builder.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        start,
        arg_layout.bit_count as i64,
    );
    let zero_start = builder.ins().iconst(start_layout.clif_type(), 0);
    let safe_start = builder.ins().select(out_of_bounds, zero_start, start);
    let shift = resize_unsigned(builder, safe_start, start_layout, arg_layout);
    let shifted = builder.ins().ushr(arg, shift);
    let resized = resize_unsigned(builder, shifted, arg_layout, result_layout);
    let zero = builder.ins().iconst(result_layout.clif_type(), 0);
    let selected = builder.ins().select(out_of_bounds, zero, resized);
    mask_value(builder, selected, result_layout)
}

/// Insert the low bits of the update, clipping the write at the result width.
fn lower_bit_slice_update(
    builder: &mut FunctionBuilder<'_>,
    arg: Value,
    layout: ScalarLayout,
    offset: DynamicBitOffset,
    update: Value,
    update_width: usize,
) -> Value {
    let mask = if update_width >= layout.bit_count {
        layout.mask()
    } else {
        (1u64 << update_width) - 1
    };
    let mask = builder.ins().iconst(types::I64, mask as i64);
    let mask = builder.ins().ishl(mask, offset.low_bits);
    let data = builder.ins().ishl(update, offset.low_bits);
    let old = resize_integer_type_unsigned(builder, arg, layout, types::I64);
    let merged = builder.ins().bitselect(mask, data, old);
    let value = builder.ins().select(offset.in_bounds, merged, old);
    let value = if layout.clif_type() == types::I64 {
        value
    } else {
        builder.ins().ireduce(layout.clif_type(), value)
    };
    mask_value(builder, value, layout)
}

/// Lowers the extended carry-out operation for native scalar widths.
fn lower_ext_carry_out(
    builder: &mut FunctionBuilder<'_>,
    lhs: Value,
    rhs: Value,
    c_in: Value,
    operand_layout: ScalarLayout,
    c_in_layout: ScalarLayout,
    result_layout: ScalarLayout,
) -> Value {
    let carry = if operand_layout.bit_count == 64 {
        let sum = builder.ins().iadd(lhs, rhs);
        let carry_from_operands = builder.ins().icmp(IntCC::UnsignedLessThan, sum, lhs);
        let c_in = resize_integer_type_unsigned(builder, c_in, c_in_layout, types::I64);
        let sum_with_carry = builder.ins().iadd(sum, c_in);
        let carry_from_input = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, sum_with_carry, sum);
        builder.ins().bor(carry_from_operands, carry_from_input)
    } else {
        let lhs = resize_integer_type_unsigned(builder, lhs, operand_layout, types::I64);
        let rhs = resize_integer_type_unsigned(builder, rhs, operand_layout, types::I64);
        let c_in = resize_integer_type_unsigned(builder, c_in, c_in_layout, types::I64);
        let sum = builder.ins().iadd(lhs, rhs);
        let sum = builder.ins().iadd(sum, c_in);
        let shifted = builder.ins().ushr_imm(sum, operand_layout.bit_count as i64);
        let bit = builder.ins().band_imm(shifted, 1);
        builder.ins().icmp_imm(IntCC::NotEqual, bit, 0)
    };
    mask_value(builder, carry, result_layout)
}

/// A scan returns the logical input width when no bit is set.
#[derive(Clone, Copy)]
enum BitScan {
    LowestSet,
    HighestSet,
    LeadingZeros,
}

/// Visit words from lowest to highest priority so each nonzero word can
/// replace the previous candidate. A partial high word has zero padding.
fn lower_bit_scan(
    builder: &mut FunctionBuilder<'_>,
    input: ComputedValue,
    layout: &NativeValueLayout,
    scan: BitScan,
) -> Result<Value, CompilerError> {
    let width = bits_bit_count(layout)?;
    let limbs = width.div_ceil(64);
    let mut result = builder.ins().iconst(types::I64, width as i64);
    for i in 0..limbs {
        let limb = if matches!(scan, BitScan::LowestSet) {
            limbs - 1 - i
        } else {
            i
        };
        let word = load_raw_bits_limb(builder, input.clone(), layout, limb)?;
        let base = (limb * 64) as i64;
        let candidate = match scan {
            BitScan::LowestSet => {
                let trailing = builder.ins().ctz(word);
                builder.ins().iadd_imm(trailing, base)
            }
            BitScan::HighestSet => {
                let leading = builder.ins().clz(word);
                builder.ins().irsub_imm(leading, base + 63)
            }
            BitScan::LeadingZeros => {
                let leading = builder.ins().clz(word);
                builder.ins().iadd_imm(leading, width as i64 - base - 64)
            }
        };
        // CLZ of a zero low word already gives the full logical width.
        if limb == 0 && matches!(scan, BitScan::LeadingZeros) {
            result = candidate;
        } else {
            let set = builder.ins().icmp_imm(IntCC::NotEqual, word, 0);
            result = builder.ins().select(set, candidate, result);
        }
    }
    Ok(result)
}

/// Add the static CLZ offset in the result width, retaining a possible
/// carry into the second limb for offsets near usize::MAX.
fn lower_count_result<'a>(
    builder: &mut FunctionBuilder<'a>,
    count: Value,
    offset: usize,
    layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let sum = builder.ins().iadd_imm(count, offset as i64);
    lower_bits_from_limbs(builder, layout, destination, |builder, limb| {
        Ok(match limb {
            0 => sum,
            1 if offset != 0 => {
                let carry = builder.ins().icmp(IntCC::UnsignedLessThan, sum, count);
                builder.ins().uextend(types::I64, carry)
            }
            _ => builder.ins().iconst(types::I64, 0),
        })
    })
}

/// Shift an arbitrary-width value by whole limbs and then by the remaining
/// bits. Normalization can also widen or narrow the result of a left shift.
fn lower_limb_shift<'a>(
    builder: &mut FunctionBuilder<'a>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    result_layout: &NativeValueLayout,
    offset: DynamicBitOffset,
    op: Binop,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let zero = builder.ins().iconst(types::I64, 0);
    let signed = op == Binop::Shra;
    let fill = if signed {
        let negative = bit_sign_condition(builder, input.clone(), input_layout)?;
        let ones = builder.ins().iconst(types::I64, -1);
        builder.ins().select(negative, ones, zero)
    } else {
        zero
    };

    if result_layout.as_scalar().is_some() {
        // A scalar shifted by a wide count still needs the full range check.
        return lower_bits_from_limbs(builder, result_layout, destination, |builder, _| {
            let word = load_extended_bits_limb(builder, input.clone(), input_layout, 0, signed)?;
            let shifted = match op {
                Binop::Shll => builder.ins().ishl(word, offset.low_bits),
                Binop::Shrl => builder.ins().ushr(word, offset.low_bits),
                Binop::Shra => builder.ins().sshr(word, offset.low_bits),
                _ => unreachable!("expected a shift"),
            };
            Ok(builder.ins().select(offset.in_bounds, shifted, fill))
        });
    }

    let wide = expect_wide_layout(result_layout)?;
    let destination = destination(builder)?;
    let whole = builder
        .ins()
        .ushr_imm(offset.low_bits, i64::from(LIMB_SHIFT));
    let part = builder
        .ins()
        .band_imm(offset.low_bits, (LIMB_BITS - 1) as i64);
    let aligned = builder.ins().icmp_imm(IntCC::Equal, part, 0);
    let reverse = builder.ins().irsub_imm(part, LIMB_BITS as i64);
    let left = op == Binop::Shll;
    // Walk in the shift direction so each adjacent word is loaded only once.
    let mut previous = fill;
    for step in 0..wide.limb_count {
        let limb = if left {
            step
        } else {
            wide.limb_count - 1 - step
        };
        let index = if left {
            // Unsigned underflow denotes a word below the input.
            builder.ins().irsub_imm(whole, limb as i64)
        } else {
            builder.ins().iadd_imm(whole, limb as i64)
        };
        let word = load_dynamic_limb(
            builder,
            input.clone(),
            input_layout,
            index,
            offset.in_bounds,
            signed.then_some(fill),
        )?;
        let (main, spill) = if left {
            (
                builder.ins().ishl(word, part),
                builder.ins().ushr(previous, reverse),
            )
        } else {
            (
                builder.ins().ushr(word, part),
                builder.ins().ishl(previous, reverse),
            )
        };
        // CLIF masks the shift count, so a shift by 64 would keep the spill.
        let spill = builder.ins().select(aligned, zero, spill);
        let value = builder.ins().bor(main, spill);
        store_wide_limb(builder, destination, wide, limb, value);
        previous = word;
    }
    Ok(ComputedValue::Address(destination))
}

/// Shift by the leading-zero count plus the static offset. The optional
/// second field receives the original count, without the offset.
fn lower_ext_normalize_left<'a>(
    builder: &mut FunctionBuilder<'a>,
    input: ComputedValue,
    input_layout: &NativeValueLayout,
    shift_offset: usize,
    layout: &NativeValueLayout,
    destination: impl Fn(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let clz = lower_bit_scan(builder, input.clone(), input_layout, BitScan::LeadingZeros)?;
    let (normalized_layout, tuple) = match layout {
        NativeValueLayout::Tuple { fields, .. } if fields.len() == 2 => {
            let base = destination(builder)?;
            let count_ptr = pointer_at_offset(builder, base, fields[1].offset);
            store_unsigned_i64_to_bits_storage(builder, count_ptr, clz, &fields[1].layout)?;
            let normalized_ptr = pointer_at_offset(builder, base, fields[0].offset);
            (fields[0].layout.as_ref(), Some((base, normalized_ptr)))
        }
        _ => (layout, None),
    };
    let width = bits_bit_count(normalized_layout)?;
    let low_bits = builder.ins().iadd_imm(clz, shift_offset.min(width) as i64);
    let in_bounds = builder
        .ins()
        .icmp_imm(IntCC::UnsignedLessThan, low_bits, width as i64);
    let value = lower_limb_shift(
        builder,
        input,
        input_layout,
        normalized_layout,
        DynamicBitOffset {
            low_bits,
            in_bounds,
        },
        Binop::Shll,
        |builder| match tuple {
            Some((_, pointer)) => Ok(pointer),
            None => destination(builder),
        },
    )?;
    if let Some((base, pointer)) = tuple {
        if normalized_layout.as_scalar().is_some() {
            store_value_to_storage(builder, pointer, value, normalized_layout)?;
        }
        Ok(ComputedValue::Address(base))
    } else {
        Ok(value)
    }
}

/// Saturate the count before splitting it into full words and a partial mask.
fn lower_wide_ext_mask_low<'a>(
    builder: &mut FunctionBuilder<'a>,
    count: ComputedValue,
    count_layout: &NativeValueLayout,
    layout: &NativeValueLayout,
    destination: impl FnOnce(&mut FunctionBuilder<'a>) -> Result<Value, CompilerError>,
) -> Result<ComputedValue, CompilerError> {
    let width = bits_bit_count(layout)?;
    let offset = lower_dynamic_bit_offset(builder, count, count_layout, width)?;
    let limit = builder.ins().iconst(types::I64, width as i64);
    let count = builder
        .ins()
        .select(offset.in_bounds, offset.low_bits, limit);
    let whole = builder.ins().ushr_imm(count, 6);
    let one = builder.ins().iconst(types::I64, 1);
    // CLIF uses the low six bits of the shift amount for an i64.
    let power = builder.ins().ishl(one, count);
    let partial = builder.ins().iadd_imm(power, -1);
    let ones = builder.ins().iconst(types::I64, -1);
    let zero = builder.ins().iconst(types::I64, 0);
    lower_bits_from_limbs(builder, layout, destination, |builder, limb| {
        let full = builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, whole, limb as i64);
        let tail = builder.ins().icmp_imm(IntCC::Equal, whole, limb as i64);
        let bits = builder.ins().select(tail, partial, zero);
        Ok(builder.ins().select(full, ones, bits))
    })
}

/// Lowers generation of a low-bit mask with saturating large counts.
fn lower_ext_mask_low(
    builder: &mut FunctionBuilder<'_>,
    count: Value,
    count_layout: ScalarLayout,
    result_layout: ScalarLayout,
) -> Value {
    let saturated = builder.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        count,
        result_layout.bit_count as i64,
    );
    let zero_count = builder.ins().iconst(count_layout.clif_type(), 0);
    let safe_count = builder.ins().select(saturated, zero_count, count);
    let shift = resize_unsigned(builder, safe_count, count_layout, result_layout);
    let one = builder.ins().iconst(result_layout.clif_type(), 1);
    let power = builder.ins().ishl(one, shift);
    let mask = builder.ins().isub(power, one);
    let all_ones = builder
        .ins()
        .iconst(result_layout.clif_type(), result_layout.mask() as i64);
    let selected = builder.ins().select(saturated, all_ones, mask);
    mask_value(builder, selected, result_layout)
}

/// Lowers signed/unsigned and optionally negated terms into a modular sum.
fn lower_ext_nary_add(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    terms: &[ir::ExtNaryAddTerm],
    values: &mut [Option<ComputedValue>],
    result_layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    let mut result = builder.ins().iconst(result_layout.clif_type(), 0);
    for term in terms {
        let term_layout = ScalarLayout::from_type(&function.get_node(term.operand).ty)?;
        let value = scalar_value_for(builder, values, term.operand)?;
        let resized = if term.signed {
            let signed = signed_value(builder, value, term_layout);
            resize_signed(builder, signed, term_layout, result_layout)
        } else {
            resize_unsigned(builder, value, term_layout, result_layout)
        };
        let contribution = if term.negated {
            builder.ins().ineg(resized)
        } else {
            resized
        };
        result = builder.ins().iadd(result, contribution);
    }
    Ok(mask_value(builder, result, result_layout))
}

/// Lowers XLS partial-product multiplies using the same deterministic
/// decomposition selected by the existing LLVM JIT.
#[allow(clippy::too_many_arguments)]
fn lower_mulp(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    op: Binop,
    lhs: NodeRef,
    rhs: NodeRef,
    values: &mut [Option<ComputedValue>],
    result_layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Tuple { fields, .. } = result_layout else {
        return Err(CompilerError::InvalidFunction(
            "partial-product multiply did not have tuple result type".into(),
        ));
    };
    if fields.len() != 2 || fields[0].layout != fields[1].layout {
        return Err(CompilerError::InvalidFunction(
            "partial-product multiply requires two equal scalar tuple fields".into(),
        ));
    }
    let element_layout = require_scalar_layout(fields[0].layout.as_ref())?;
    let lhs_layout = ScalarLayout::from_type(&function.get_node(lhs).ty)?;
    let rhs_layout = ScalarLayout::from_type(&function.get_node(rhs).ty)?;
    let lhs_value = scalar_value_for(builder, values, lhs)?;
    let rhs_value = scalar_value_for(builder, values, rhs)?;
    let (lhs_value, rhs_value) = if op == Binop::Smulp {
        let lhs_signed = signed_value(builder, lhs_value, lhs_layout);
        let rhs_signed = signed_value(builder, rhs_value, rhs_layout);
        (
            resize_signed(builder, lhs_signed, lhs_layout, element_layout),
            resize_signed(builder, rhs_signed, rhs_layout, element_layout),
        )
    } else {
        (
            resize_unsigned(builder, lhs_value, lhs_layout, element_layout),
            resize_unsigned(builder, rhs_value, rhs_layout, element_layout),
        )
    };
    let product = builder.ins().imul(lhs_value, rhs_value);
    let product = mask_value(builder, product, element_layout);
    let offset_value = mulp_offset_for_llvm_jit(element_layout.bit_count);
    let offset = builder
        .ins()
        .iconst(element_layout.clif_type(), offset_value as i64);
    let residual = builder.ins().isub(product, offset);
    let residual = mask_value(builder, residual, element_layout);
    let first = pointer_at_offset(builder, destination, fields[0].offset);
    let second = pointer_at_offset(builder, destination, fields[1].offset);
    store_value_to_storage(
        builder,
        first,
        ComputedValue::Scalar(offset),
        fields[0].layout.as_ref(),
    )?;
    store_value_to_storage(
        builder,
        second,
        ComputedValue::Scalar(residual),
        fields[1].layout.as_ref(),
    )?;
    Ok(())
}

/// Returns XLS LLVM JIT's deterministic partial-product offset.
fn mulp_offset_for_llvm_jit(result_width: usize) -> u64 {
    let low_width = result_width.saturating_sub(2);
    let high_width = result_width - low_width;
    let low_shift = low_width.saturating_sub(1).min(3);
    let low = if low_width == 0 {
        0
    } else {
        ((1u64 << low_width) - 1) >> low_shift
    };
    let high = if high_width == 0 {
        0
    } else {
        (1u64 << (high_width - 1)) - 1
    };
    (high << low_width) | low
}

/// Lowers indexing into a native array, returning either an element scalar or
/// an address into a nested array value.
fn lower_array_index(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    array: NodeRef,
    indices: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: &NativeValueLayout,
    pointer_type: ClifType,
) -> Result<ComputedValue, CompilerError> {
    if indices.is_empty() {
        let value = computed_value_for(values, array)?;
        let input_layout = NativeValueLayout::from_type(&function.get_node(array).ty)?;
        if input_layout != *layout {
            return Err(CompilerError::InvalidFunction(format!(
                "zero-index array_index result layout disagrees with input at {}",
                node.text_id
            )));
        }
        return Ok(value);
    }
    if let NativeValueLayout::Scalar(layout) = layout
        && layout.byte_count != 0
    {
        return deferred_scalar_array_index(function, node, array, indices, values, *layout);
    }
    let mut pointer = if layout.byte_count() == 0 {
        None
    } else {
        Some(address_value_for(values, array)?)
    };
    let mut current_layout = NativeValueLayout::from_type(&function.get_node(array).ty)?;
    for index in indices {
        let NativeValueLayout::Array {
            element,
            element_count,
        } = current_layout
        else {
            return Err(CompilerError::InvalidFunction(format!(
                "array_index exceeds array dimensions at {}",
                node.text_id
            )));
        };
        if element_count == 0 {
            return Err(CompilerError::UnsupportedType(
                "zero-length native arrays are not supported for indexing".into(),
            ));
        }
        let index_layout = NativeValueLayout::from_type(&function.get_node(*index).ty)?;
        let bounded = bounded_array_index(
            builder,
            computed_value_for(values, *index)?,
            &index_layout,
            element_count,
            pointer_type,
            bits_node_is_statically_less_than(function, *index, element_count),
        )?;
        if let Some(current_pointer) = pointer {
            pointer = Some(array_element_pointer_from_address_index(
                builder,
                current_pointer,
                bounded.address_index,
                element.byte_count(),
            ));
        }
        current_layout = *element;
    }
    if &current_layout != layout {
        return Err(CompilerError::InvalidFunction(format!(
            "array_index result layout disagrees with result type at {}",
            node.text_id
        )));
    }
    match pointer {
        Some(pointer) => Ok(load_value_from_storage(builder, pointer, layout)),
        None => Ok(zero_sized_computed_value(layout)),
    }
}

/// Builds a scalar array-index recipe whose address calculation is emitted
/// only when the selected scalar is consumed.
fn deferred_scalar_array_index(
    function: &ir::NodeGraph,
    node: &ir::Node,
    array: NodeRef,
    indices: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: ScalarLayout,
) -> Result<ComputedValue, CompilerError> {
    let array_pointer = address_value_for(values, array)?;
    let mut current_layout = NativeValueLayout::from_type(&function.get_node(array).ty)?;
    let mut dimensions = Vec::with_capacity(indices.len());
    for index in indices {
        let NativeValueLayout::Array {
            element,
            element_count,
        } = current_layout
        else {
            return Err(CompilerError::InvalidFunction(format!(
                "array_index exceeds array dimensions at {}",
                node.text_id
            )));
        };
        if element_count == 0 {
            return Err(CompilerError::UnsupportedType(
                "zero-length native arrays are not supported for indexing".into(),
            ));
        }
        dimensions.push(DeferredArrayIndexDimension {
            index: computed_value_for(values, *index)?,
            index_layout: NativeValueLayout::from_type(&function.get_node(*index).ty)?,
            element_count,
            element_byte_count: element.byte_count(),
            statically_in_bounds: bits_node_is_statically_less_than(
                function,
                *index,
                element_count,
            ),
        });
        current_layout = *element;
    }
    if current_layout != NativeValueLayout::Scalar(layout) {
        return Err(CompilerError::InvalidFunction(format!(
            "array_index result layout disagrees with result type at {}",
            node.text_id
        )));
    }
    Ok(ComputedValue::ScalarArrayIndex(Box::new(
        DeferredScalarArrayIndex {
            array_pointer,
            dimensions,
            layout,
        },
    )))
}

/// Emits a deferred scalar array-index recipe and returns the selected value.
fn materialize_deferred_scalar_array_index(
    builder: &mut FunctionBuilder<'_>,
    value: DeferredScalarArrayIndex,
) -> Result<Value, CompilerError> {
    let mut pointer = value.array_pointer;
    for dimension in value.dimensions {
        let bounded = bounded_array_index(
            builder,
            dimension.index,
            &dimension.index_layout,
            dimension.element_count,
            builder.func.dfg.value_type(pointer),
            dimension.statically_in_bounds,
        )?;
        pointer = array_element_pointer_from_address_index(
            builder,
            pointer,
            bounded.address_index,
            dimension.element_byte_count,
        );
    }
    let ComputedValue::Scalar(value) =
        load_value_from_storage(builder, pointer, &NativeValueLayout::Scalar(value.layout))
    else {
        unreachable!("scalar array-index recipe has scalar layout")
    };
    Ok(value)
}

fn lower_scalar_literal(
    builder: &mut FunctionBuilder<'_>,
    literal: &IrValue,
    layout: ScalarLayout,
) -> Result<Value, CompilerError> {
    if layout.bit_count == 0 {
        return Ok(builder.ins().iconst(layout.clif_type(), 0));
    }
    let value = literal
        .to_u64()
        .map_err(|error| CompilerError::Value(error.to_string()))?;
    layout.validate_value(value)?;
    Ok(builder.ins().iconst(layout.clif_type(), value as i64))
}

fn lower_array_construction(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    elements: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: &NativeValueLayout,
    non_overlapping: bool,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Array {
        element,
        element_count,
    } = layout
    else {
        return Err(CompilerError::InvalidFunction(
            "array node did not have array result type".into(),
        ));
    };
    if elements.len() != *element_count {
        return Err(CompilerError::InvalidFunction(
            "array node operand count disagrees with its result type".into(),
        ));
    }
    let values = preload_scalar_storage_views(builder, elements, values)?;
    for (index, value) in values.into_iter().enumerate() {
        let pointer = pointer_at_offset(builder, destination, index * element.byte_count());
        if non_overlapping {
            store_nonoverlapping_value_to_storage(builder, pointer, value, element)?;
        } else {
            store_value_to_storage(builder, pointer, value, element)?;
        }
    }
    Ok(())
}

fn lower_tuple_construction(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    elements: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: &NativeValueLayout,
    non_overlapping: bool,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Tuple { fields, .. } = layout else {
        return Err(CompilerError::InvalidFunction(
            "tuple node did not have tuple result type".into(),
        ));
    };
    if elements.len() != fields.len() {
        return Err(CompilerError::InvalidFunction(
            "tuple node operand count disagrees with its result type".into(),
        ));
    }
    let values = preload_scalar_storage_views(builder, elements, values)?;
    for (value, field) in values.into_iter().zip(fields.iter()) {
        let pointer = pointer_at_offset(builder, destination, field.offset);
        if non_overlapping {
            store_nonoverlapping_value_to_storage(builder, pointer, value, field.layout.as_ref())?;
        } else {
            store_value_to_storage(builder, pointer, value, field.layout.as_ref())?;
        }
    }
    Ok(())
}

/// Loads deferred scalar aggregate views before aggregate destination writes.
fn preload_scalar_storage_views(
    builder: &mut FunctionBuilder<'_>,
    elements: &[NodeRef],
    values: &[Option<ComputedValue>],
) -> Result<Vec<ComputedValue>, CompilerError> {
    elements
        .iter()
        .map(|element| {
            let value = computed_value_for(values, *element)?;
            match value {
                ComputedValue::ScalarAddress { .. } | ComputedValue::ScalarArrayIndex(_) => {
                    Ok(ComputedValue::Scalar(materialize_scalar(builder, value)?))
                }
                _ => Ok(value),
            }
        })
        .collect()
}

fn lower_tuple_index(
    builder: &mut FunctionBuilder<'_>,
    tuple: NodeRef,
    index: usize,
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    tuple_layout: &NativeValueLayout,
    node: &ir::Node,
) -> Result<ComputedValue, CompilerError> {
    let NativeValueLayout::Tuple { fields, .. } = tuple_layout else {
        return Err(CompilerError::InvalidFunction(format!(
            "tuple_index operand is not a tuple at {}",
            node.text_id
        )));
    };
    let field = fields.get(index).ok_or_else(|| {
        CompilerError::InvalidFunction(format!("tuple_index is out of bounds at {}", node.text_id))
    })?;
    if field.layout.as_ref() != result_layout {
        return Err(CompilerError::InvalidFunction(format!(
            "tuple_index result layout disagrees with result type at {}",
            node.text_id
        )));
    }
    if result_layout.byte_count() == 0 {
        return Ok(zero_sized_computed_value(result_layout));
    }
    if let Some(ComputedValue::BlockResults(call)) = values[tuple.index] {
        let result = builder.inst_results(call)[index];
        let scalar = result_layout
            .as_scalar()
            .expect("direct scalar block result");
        return Ok(ComputedValue::Scalar(mask_value(builder, result, scalar)));
    }
    let tuple_pointer = address_value_for(values, tuple)?;
    if let NativeValueLayout::Scalar(layout) = result_layout {
        Ok(ComputedValue::ScalarAddress {
            pointer: tuple_pointer,
            offset: field.offset,
            layout: *layout,
        })
    } else {
        let field_pointer = pointer_at_offset(builder, tuple_pointer, field.offset);
        Ok(deferred_value_from_storage(field_pointer, result_layout))
    }
}

fn lower_array_concat(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    args: &[NodeRef],
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    non_overlapping: bool,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Array {
        element,
        element_count,
    } = result_layout
    else {
        return Err(CompilerError::InvalidFunction(
            "array_concat node did not have array result type".into(),
        ));
    };
    if args.is_empty() {
        return Err(CompilerError::InvalidFunction(
            "array_concat requires at least one operand".into(),
        ));
    }
    let mut destination_start = 0usize;
    for arg in args {
        let Type::Array(arg_ty) = &function.get_node(*arg).ty else {
            return Err(CompilerError::InvalidFunction(
                "array_concat operand did not have array type".into(),
            ));
        };
        copy_array_elements(
            builder,
            destination,
            destination_start,
            expect_address(computed_value_for(values, *arg)?)?,
            arg_ty.element_count,
            element,
            non_overlapping,
        )?;
        destination_start += arg_ty.element_count;
    }
    if destination_start != *element_count {
        return Err(CompilerError::InvalidFunction(
            "array_concat result length disagrees with operands".into(),
        ));
    }
    Ok(())
}

/// Compares native values recursively without observing tuple padding bytes.
fn lower_value_equality(
    builder: &mut FunctionBuilder<'_>,
    lhs: ComputedValue,
    rhs: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<Value, CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(builder.ins().iconst(types::I8, 1));
    }
    match layout {
        NativeValueLayout::Scalar(_) => {
            let lhs = materialize_scalar(builder, lhs)?;
            let rhs = materialize_scalar(builder, rhs)?;
            Ok(builder.ins().icmp(IntCC::Equal, lhs, rhs))
        }
        NativeValueLayout::WideBits(wide) => {
            let lhs = expect_address(lhs)?;
            let rhs = expect_address(rhs)?;
            let mut equal = builder.ins().iconst(types::I8, 1);
            for limb in 0..wide.limb_count {
                let offset = (limb * std::mem::size_of::<u64>()) as i32;
                let lhs_limb = builder.ins().load(types::I64, MemFlags::new(), lhs, offset);
                let rhs_limb = builder.ins().load(types::I64, MemFlags::new(), rhs, offset);
                let limb_equal = builder.ins().icmp(IntCC::Equal, lhs_limb, rhs_limb);
                equal = builder.ins().band(equal, limb_equal);
            }
            Ok(equal)
        }
        NativeValueLayout::Array {
            element,
            element_count,
        } => {
            let lhs = expect_address(lhs)?;
            let rhs = expect_address(rhs)?;
            let mut equal = builder.ins().iconst(types::I8, 1);
            for index in 0..*element_count {
                let offset = index * element.byte_count();
                let lhs_pointer = pointer_at_offset(builder, lhs, offset);
                let rhs_pointer = pointer_at_offset(builder, rhs, offset);
                let lhs_child = load_value_from_storage(builder, lhs_pointer, element);
                let rhs_child = load_value_from_storage(builder, rhs_pointer, element);
                let child_equal = lower_value_equality(builder, lhs_child, rhs_child, element)?;
                equal = builder.ins().band(equal, child_equal);
            }
            Ok(equal)
        }
        NativeValueLayout::Tuple { fields, .. } => {
            let lhs = expect_address(lhs)?;
            let rhs = expect_address(rhs)?;
            let mut equal = builder.ins().iconst(types::I8, 1);
            for field in fields {
                let lhs_pointer = pointer_at_offset(builder, lhs, field.offset);
                let rhs_pointer = pointer_at_offset(builder, rhs, field.offset);
                let lhs_child =
                    load_value_from_storage(builder, lhs_pointer, field.layout.as_ref());
                let rhs_child =
                    load_value_from_storage(builder, rhs_pointer, field.layout.as_ref());
                let child_equal =
                    lower_value_equality(builder, lhs_child, rhs_child, field.layout.as_ref())?;
                equal = builder.ins().band(equal, child_equal);
            }
            Ok(equal)
        }
        NativeValueLayout::Token => Ok(builder.ins().iconst(types::I8, 1)),
    }
}

fn copy_array_elements(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    destination_start: usize,
    source: Value,
    source_element_count: usize,
    element_layout: &NativeValueLayout,
    non_overlapping: bool,
) -> Result<(), CompilerError> {
    let element_byte_count = element_layout.byte_count();
    let destination_offset = destination_start
        .checked_mul(element_byte_count)
        .ok_or_else(|| CompilerError::UnsupportedType("array copy offset overflow".into()))?;
    let byte_count = source_element_count
        .checked_mul(element_byte_count)
        .ok_or_else(|| CompilerError::UnsupportedType("array copy size overflow".into()))?;
    let destination = pointer_at_offset(builder, destination, destination_offset);
    if non_overlapping {
        emit_nonoverlapping_memory_copy(builder, destination, source, byte_count)
    } else {
        emit_memory_copy(builder, destination, source, byte_count)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_array_slice(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    destination: Value,
    array: NodeRef,
    start: NodeRef,
    values: &[Option<ComputedValue>],
    result_layout: &NativeValueLayout,
    pointer_type: ClifType,
    non_overlapping: bool,
) -> Result<(), CompilerError> {
    let NativeValueLayout::Array {
        element: result_element,
        element_count: result_count,
    } = result_layout
    else {
        return Err(CompilerError::InvalidFunction(
            "array_slice node did not have array result type".into(),
        ));
    };
    let NativeValueLayout::Array {
        element: input_element,
        element_count: input_count,
    } = NativeValueLayout::from_type(&function.get_node(array).ty)?
    else {
        return Err(CompilerError::InvalidFunction(
            "array_slice operand did not have array type".into(),
        ));
    };
    if input_element.as_ref() != result_element.as_ref() {
        return Err(CompilerError::InvalidFunction(
            "array_slice element layout disagrees with result type".into(),
        ));
    }
    let source = address_value_for(values, array)?;
    let start_value = computed_value_for(values, start)?;
    let start_layout = NativeValueLayout::from_type(&function.get_node(start).ty)?;
    for output_index in 0..*result_count {
        let source_element = clamped_array_element_pointer_for_bits(
            builder,
            source,
            start_value.clone(),
            &start_layout,
            input_count,
            output_index,
            input_element.byte_count(),
            pointer_type,
        )?;
        let destination_element = pointer_at_offset(
            builder,
            destination,
            output_index * result_element.byte_count(),
        );
        let element = load_value_from_storage(builder, source_element, result_element);
        if non_overlapping {
            store_nonoverlapping_value_to_storage(
                builder,
                destination_element,
                element,
                result_element,
            )?;
        } else {
            store_value_to_storage(builder, destination_element, element, result_element)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_array_update(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    node_ref: NodeRef,
    return_node: Option<NodeRef>,
    output_pointer: Value,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    array: NodeRef,
    value: NodeRef,
    indices: &[NodeRef],
    values: &[Option<ComputedValue>],
    layout: &NativeValueLayout,
    pointer_type: ClifType,
) -> Result<ComputedValue, CompilerError> {
    if indices.is_empty() {
        return Ok(computed_value_for(values, value)?);
    }
    let destination = if layout.byte_count() == 0 {
        None
    } else if scratch_plan.in_place_array_updates.contains(&node_ref) {
        Some(address_value_for(values, array)?)
    } else {
        let destination = materialized_destination(
            builder,
            node_ref,
            return_node,
            output_pointer,
            scratch_pointer,
            scratch_plan,
        )?;
        let array = computed_value_for(values, array)?;
        if Some(node_ref) != return_node {
            store_nonoverlapping_value_to_storage(builder, destination, array, layout)?;
        } else {
            store_value_to_storage(builder, destination, array, layout)?;
        }
        Some(destination)
    };
    let mut target = destination;
    let mut target_layout = layout.clone();
    let mut all_in_bounds = None;
    for index in indices {
        let NativeValueLayout::Array {
            element,
            element_count,
        } = target_layout
        else {
            return Err(CompilerError::InvalidFunction(format!(
                "array_update exceeds array dimensions at {}",
                node.text_id
            )));
        };
        let index_layout = NativeValueLayout::from_type(&function.get_node(*index).ty)?;
        if element_count == 0 {
            return Err(CompilerError::UnsupportedType(
                "zero-length native arrays are not supported for updates".into(),
            ));
        }
        let bounded = bounded_array_index(
            builder,
            computed_value_for(values, *index)?,
            &index_layout,
            element_count,
            pointer_type,
            bits_node_is_statically_less_than(function, *index, element_count),
        )?;
        all_in_bounds = combine_optional_conditions(builder, all_in_bounds, bounded.in_bounds);
        if let Some(current_target) = target {
            target = Some(array_element_pointer_from_address_index(
                builder,
                current_target,
                bounded.address_index,
                element.byte_count(),
            ));
        }
        target_layout = *element;
    }
    let Some(target) = target else {
        return Ok(ComputedValue::ZeroSized);
    };
    let replacement = computed_value_for(values, value)?;
    if let Some(condition) = all_in_bounds {
        let original = load_value_from_storage(builder, target, &target_layout);
        write_selected_value_to_storage(
            builder,
            target,
            condition,
            replacement,
            Some(original),
            &target_layout,
        )?;
    } else {
        store_value_to_storage(builder, target, replacement, &target_layout)?;
    }
    Ok(ComputedValue::Address(destination.expect(
        "nonempty array update has materialized destination",
    )))
}

#[allow(clippy::too_many_arguments)]
fn lower_gate(
    builder: &mut FunctionBuilder<'_>,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    predicate: Value,
    gated: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    let enabled = builder.ins().icmp_imm(IntCC::NotEqual, predicate, 0);
    selected_value(
        builder,
        scratch_pointer,
        scratch_plan,
        enabled,
        gated,
        None,
        layout,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_sel(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    selector: NodeRef,
    cases: &[NodeRef],
    default: Option<NodeRef>,
    values: &mut [Option<ComputedValue>],
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    // Without a default, the verifier guarantees exhaustive cases. Use
    // the last one as the fallback and omit its comparison.
    let (initial, cases) = match default {
        Some(default) => (default, cases),
        None => {
            let (&last, rest) = cases.split_last().ok_or_else(|| {
                CompilerError::InvalidFunction("sel requires a case or default".into())
            })?;
            (last, rest)
        }
    };
    let mut result = computed_value_for(values, initial)?;
    if cases.is_empty() || layout.byte_count() == 0 {
        // Scalar selects own register values, not storage aliases. In
        // particular, a default-only select must load a deferred array element
        // before its backing scratch storage can be reused or updated.
        return match layout {
            NativeValueLayout::Scalar(_) => {
                Ok(ComputedValue::Scalar(materialize_scalar(builder, result)?))
            }
            _ => Ok(result),
        };
    }
    let selector_layout = NativeValueLayout::from_type(&function.get_node(selector).ty)?;
    let (index_value, in_bounds) = if let NativeValueLayout::Scalar(scalar) = selector_layout {
        let value = scalar_value_for(builder, values, selector)?;
        if scalar.bit_count == 1 {
            // Case zero is the false value. The fallback is case one.
            return selected_value(
                builder,
                scratch_pointer,
                scratch_plan,
                value,
                result,
                Some(computed_value_for(values, cases[0])?),
                layout,
            );
        }
        (value, None)
    } else {
        // A wide selector must not match a case on its low limb alone.
        let offset = lower_dynamic_bit_offset(
            builder,
            computed_value_for(values, selector)?,
            &selector_layout,
            cases.len(),
        )?;
        (offset.low_bits, Some(offset.in_bounds))
    };
    for (index, case) in cases.iter().enumerate().rev() {
        let mut selected = builder
            .ins()
            .icmp_imm(IntCC::Equal, index_value, index as i64);
        if let Some(in_bounds) = in_bounds {
            selected = builder.ins().band(in_bounds, selected);
        }
        result = selected_value(
            builder,
            scratch_pointer,
            scratch_plan,
            selected,
            computed_value_for(values, *case)?,
            Some(result),
            layout,
        )?;
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn lower_priority_sel(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    selector: NodeRef,
    cases: &[NodeRef],
    default: Option<NodeRef>,
    values: &mut [Option<ComputedValue>],
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    let Some(default) = default else {
        return Err(CompilerError::UnsupportedNode(format!(
            "priority_sel without default at node {}",
            node.text_id
        )));
    };
    let mut result = computed_value_for(values, default)?;
    if layout.byte_count() == 0 {
        return Ok(result);
    }
    let selector_value = computed_value_for(values, selector)?;
    let selector_layout = NativeValueLayout::from_type(&function.get_node(selector).ty)?;
    for (index, case) in cases.iter().enumerate().rev() {
        let selected = computed_bit_is_set(builder, &selector_value, &selector_layout, index)?;
        result = selected_value(
            builder,
            scratch_pointer,
            scratch_plan,
            selected,
            computed_value_for(values, *case)?,
            Some(result),
            layout,
        )?;
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn lower_one_hot_sel(
    builder: &mut FunctionBuilder<'_>,
    function: &ir::NodeGraph,
    node: &ir::Node,
    node_ref: NodeRef,
    return_node: Option<NodeRef>,
    output_pointer: Value,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    selector: NodeRef,
    cases: &[NodeRef],
    values: &mut [Option<ComputedValue>],
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    if cases.is_empty() {
        return Err(unsupported_node(node));
    }
    if layout.byte_count() == 0 {
        return Ok(zero_sized_computed_value(layout));
    }
    let selector_value = computed_value_for(values, selector)?;
    let selector_layout = NativeValueLayout::from_type(&function.get_node(selector).ty)?;
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let mut result = builder.ins().iconst(scalar.clif_type(), 0);
            for (index, case) in cases.iter().enumerate() {
                let active =
                    computed_bit_is_set(builder, &selector_value, &selector_layout, index)?;
                let case = scalar_value_for(builder, values, *case)?;
                let with_case = builder.ins().bor(result, case);
                result = builder.ins().select(active, with_case, result);
            }
            Ok(ComputedValue::Scalar(mask_value(builder, result, *scalar)))
        }
        NativeValueLayout::WideBits(_)
        | NativeValueLayout::Array { .. }
        | NativeValueLayout::Tuple { .. } => {
            let destination = materialized_destination(
                builder,
                node_ref,
                return_node,
                output_pointer,
                scratch_pointer,
                scratch_plan,
            )?;
            write_zero_value_to_storage(builder, destination, layout)?;
            for (index, case) in cases.iter().enumerate() {
                let active =
                    computed_bit_is_set(builder, &selector_value, &selector_layout, index)?;
                write_selected_or_value_to_storage(
                    builder,
                    destination,
                    active,
                    computed_value_for(values, *case)?,
                    layout,
                )?;
            }
            Ok(ComputedValue::Address(destination))
        }
        NativeValueLayout::Token => Ok(ComputedValue::ZeroSized),
    }
}

/// Widen before selecting the extra bit for an all-zero input.
fn lower_one_hot(
    builder: &mut FunctionBuilder<'_>,
    arg: Value,
    arg_layout: ScalarLayout,
    result_layout: ScalarLayout,
    lsb_prio: bool,
) -> Value {
    let word = resize_integer_type_unsigned(builder, arg, arg_layout, types::I64);
    let selected = isolate_priority_bit(builder, word, lsb_prio);
    let empty = builder.ins().icmp_imm(IntCC::Equal, word, 0);
    let sentinel = builder
        .ins()
        .iconst(types::I64, (1u64 << arg_layout.bit_count) as i64);
    let result = builder.ins().select(empty, sentinel, selected);
    if result_layout.clif_type() == types::I64 {
        result
    } else {
        builder.ins().ireduce(result_layout.clif_type(), result)
    }
}

/// Encode ORs every set bit's index. A nonempty limb contributes its base
/// index. The low index bits depend only on the position within a limb.
fn lower_wide_encode(
    builder: &mut FunctionBuilder<'_>,
    input: Value,
    layout: WideBitsLayout,
    result: ScalarLayout,
) -> Value {
    let ty = result.clif_type();
    let zero = builder.ins().iconst(ty, 0);
    let mut encoded = zero;
    let mut folded = builder.ins().iconst(types::I64, 0);
    for i in 0..layout.limb_count {
        let mut word = load_wide_limb(builder, input, i);
        if i + 1 == layout.limb_count {
            word = builder.ins().band_imm(word, layout.high_mask() as i64);
        }
        folded = builder.ins().bor(folded, word);
        let any = builder.ins().icmp_imm(IntCC::NotEqual, word, 0);
        let base = builder.ins().iconst(ty, (i * LIMB_BITS) as i64);
        let contribution = builder.ins().select(any, base, zero);
        encoded = builder.ins().bor(encoded, contribution);
    }
    // Build one constant mask per low index bit at compile time. For
    // example, bit 0 is set if any odd position is set (0xaaaa...).
    for bit in 0..LIMB_SHIFT {
        let mask = (0..LIMB_BITS)
            .filter(|i| i & (1 << bit) != 0)
            .fold(0u64, |mask, i| mask | (1u64 << i));
        let selected = builder.ins().band_imm(folded, mask as i64);
        let any = builder.ins().icmp_imm(IntCC::NotEqual, selected, 0);
        let flag = builder.ins().iconst(ty, 1 << bit);
        let contribution = builder.ins().select(any, flag, zero);
        encoded = builder.ins().bor(encoded, contribution);
    }
    encoded
}

fn lower_encode(
    builder: &mut FunctionBuilder<'_>,
    arg: Value,
    arg_layout: ScalarLayout,
    result_layout: ScalarLayout,
) -> Value {
    let mut result = builder.ins().iconst(result_layout.clif_type(), 0);
    for index in 0..arg_layout.bit_count {
        let selected = bit_is_set(builder, arg, arg_layout, index);
        let encoded = builder
            .ins()
            .iconst(result_layout.clif_type(), index as i64);
        let zero = builder.ins().iconst(result_layout.clif_type(), 0);
        let contribution = builder.ins().select(selected, encoded, zero);
        result = builder.ins().bor(result, contribution);
    }
    mask_value(builder, result, result_layout)
}

fn lower_decode(
    builder: &mut FunctionBuilder<'_>,
    arg: Value,
    arg_layout: ScalarLayout,
    result_layout: ScalarLayout,
) -> Value {
    let in_bounds =
        builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, arg, result_layout.bit_count as i64);
    let shift = resize_unsigned(builder, arg, arg_layout, result_layout);
    let one = builder.ins().iconst(result_layout.clif_type(), 1);
    let decoded = builder.ins().ishl(one, shift);
    let zero = builder.ins().iconst(result_layout.clif_type(), 0);
    builder.ins().select(in_bounds, decoded, zero)
}

fn bit_is_set(
    builder: &mut FunctionBuilder<'_>,
    value: Value,
    layout: ScalarLayout,
    index: usize,
) -> Value {
    if index >= layout.bit_count {
        return builder.ins().icmp(IntCC::NotEqual, value, value);
    }
    let masked = builder.ins().band_imm(value, (1u64 << index) as i64);
    builder.ins().icmp_imm(IntCC::NotEqual, masked, 0)
}

/// Tests a selector bit in either scalar or memory-backed bitvector storage.
fn computed_bit_is_set(
    builder: &mut FunctionBuilder<'_>,
    value: &ComputedValue,
    layout: &NativeValueLayout,
    index: usize,
) -> Result<Value, CompilerError> {
    if index >= bits_bit_count(layout)? {
        return Ok(builder.ins().iconst(types::I8, 0));
    }
    let limb = load_raw_bits_limb(builder, value.clone(), layout, index / 64)?;
    let masked = builder.ins().band_imm(limb, (1u64 << (index % 64)) as i64);
    Ok(builder.ins().icmp_imm(IntCC::NotEqual, masked, 0))
}

#[allow(clippy::too_many_arguments)]
fn selected_value(
    builder: &mut FunctionBuilder<'_>,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
    condition: Value,
    when_true: ComputedValue,
    when_false: Option<ComputedValue>,
    layout: &NativeValueLayout,
) -> Result<ComputedValue, CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(zero_sized_computed_value(layout));
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let true_value = materialize_scalar(builder, when_true)?;
            let false_value = match when_false {
                Some(value) => materialize_scalar(builder, value)?,
                None => builder.ins().iconst(scalar.clif_type(), 0),
            };
            Ok(ComputedValue::Scalar(builder.ins().select(
                condition,
                true_value,
                false_value,
            )))
        }
        NativeValueLayout::WideBits(_)
        | NativeValueLayout::Array { .. }
        | NativeValueLayout::Tuple { .. } => {
            let true_source = expect_address(when_true)?;
            let false_source = match when_false {
                Some(value) => expect_address(value)?,
                None => gate_zero_pointer(builder, scratch_pointer, scratch_plan)?,
            };
            Ok(ComputedValue::Address(builder.ins().select(
                condition,
                true_source,
                false_source,
            )))
        }
        NativeValueLayout::Token => Ok(ComputedValue::ZeroSized),
    }
}

fn write_selected_value_to_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    condition: Value,
    when_true: ComputedValue,
    when_false: Option<ComputedValue>,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let false_value = match when_false {
                Some(value) => materialize_scalar(builder, value)?,
                None => builder.ins().iconst(scalar.clif_type(), 0),
            };
            let when_true = materialize_scalar(builder, when_true)?;
            let selected = builder.ins().select(condition, when_true, false_value);
            builder
                .ins()
                .store(MemFlags::new(), selected, destination, 0);
        }
        NativeValueLayout::WideBits(wide) => {
            let true_source = expect_address(when_true)?;
            let false_source = when_false.map(expect_address).transpose()?;
            for limb in 0..wide.limb_count {
                let offset = (limb * std::mem::size_of::<u64>()) as i32;
                let true_limb =
                    builder
                        .ins()
                        .load(types::I64, MemFlags::new(), true_source, offset);
                let false_limb = if let Some(false_source) = false_source {
                    builder
                        .ins()
                        .load(types::I64, MemFlags::new(), false_source, offset)
                } else {
                    builder.ins().iconst(types::I64, 0)
                };
                let selected = builder.ins().select(condition, true_limb, false_limb);
                builder
                    .ins()
                    .store(MemFlags::new(), selected, destination, offset);
            }
        }
        NativeValueLayout::Array { .. } | NativeValueLayout::Tuple { .. } => {
            let true_source = expect_address(when_true)?;
            let false_source = when_false.map(expect_address).transpose()?;
            emit_selected_memory_copy(
                builder,
                destination,
                condition,
                true_source,
                false_source,
                layout.byte_count(),
            )?;
        }
        NativeValueLayout::Token => {}
    }
    Ok(())
}

fn write_zero_value_to_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let zero = builder.ins().iconst(scalar.clif_type(), 0);
            builder.ins().store(MemFlags::new(), zero, destination, 0);
        }
        NativeValueLayout::WideBits(wide) => {
            let zero = builder.ins().iconst(types::I64, 0);
            for limb in 0..wide.limb_count {
                builder.ins().store(
                    MemFlags::new(),
                    zero,
                    destination,
                    (limb * std::mem::size_of::<u64>()) as i32,
                );
            }
        }
        NativeValueLayout::Array { .. } | NativeValueLayout::Tuple { .. } => {
            emit_memory_zero(builder, destination, layout.byte_count())?;
        }
        NativeValueLayout::Token => {}
    }
    Ok(())
}

fn write_selected_or_value_to_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    condition: Value,
    value: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let current = builder
                .ins()
                .load(scalar.clif_type(), MemFlags::new(), destination, 0);
            let value = materialize_scalar(builder, value)?;
            let combined = builder.ins().bor(current, value);
            let selected = builder.ins().select(condition, combined, current);
            builder
                .ins()
                .store(MemFlags::new(), selected, destination, 0);
        }
        NativeValueLayout::WideBits(wide) => {
            let source = expect_address(value)?;
            for limb in 0..wide.limb_count {
                let offset = (limb * std::mem::size_of::<u64>()) as i32;
                let current = builder
                    .ins()
                    .load(types::I64, MemFlags::new(), destination, offset);
                let source_limb = builder
                    .ins()
                    .load(types::I64, MemFlags::new(), source, offset);
                let combined = builder.ins().bor(current, source_limb);
                let selected = builder.ins().select(condition, combined, current);
                builder
                    .ins()
                    .store(MemFlags::new(), selected, destination, offset);
            }
        }
        NativeValueLayout::Array {
            element,
            element_count,
        } => {
            let source = expect_address(value)?;
            for index in 0..*element_count {
                let offset = index * element.byte_count();
                let destination_element = pointer_at_offset(builder, destination, offset);
                let source_element = pointer_at_offset(builder, source, offset);
                let value = load_value_from_storage(builder, source_element, element);
                write_selected_or_value_to_storage(
                    builder,
                    destination_element,
                    condition,
                    value,
                    element,
                )?;
            }
        }
        NativeValueLayout::Tuple { fields, .. } => {
            let source = expect_address(value)?;
            for field in fields {
                let destination_field = pointer_at_offset(builder, destination, field.offset);
                let source_field = pointer_at_offset(builder, source, field.offset);
                let value = load_value_from_storage(builder, source_field, field.layout.as_ref());
                write_selected_or_value_to_storage(
                    builder,
                    destination_field,
                    condition,
                    value,
                    field.layout.as_ref(),
                )?;
            }
        }
        NativeValueLayout::Token => {}
    }
    Ok(())
}

fn array_element_pointer_from_address_index(
    builder: &mut FunctionBuilder<'_>,
    array_pointer: Value,
    address_index: Value,
    element_byte_count: usize,
) -> Value {
    let offset = if element_byte_count == 1 {
        address_index
    } else {
        builder
            .ins()
            .imul_imm(address_index, element_byte_count as i64)
    };
    builder.ins().iadd(array_pointer, offset)
}

#[allow(clippy::too_many_arguments)]
fn clamped_array_element_pointer_for_bits(
    builder: &mut FunctionBuilder<'_>,
    array_pointer: Value,
    index: ComputedValue,
    index_layout: &NativeValueLayout,
    element_count: usize,
    additional_index: usize,
    element_byte_count: usize,
    pointer_type: ClifType,
) -> Result<Value, CompilerError> {
    let max_index = element_count - 1;
    if max_index as u128 > i64::MAX as u128 {
        return Err(CompilerError::UnsupportedType(
            "array dimensions larger than i64::MAX are unsupported".into(),
        ));
    }
    let bounded = if additional_index > max_index {
        builder.ins().iconst(pointer_type, max_index as i64)
    } else {
        let max_start = max_index - additional_index;
        let bounded_start = bounded_array_index(
            builder,
            index,
            index_layout,
            max_start + 1,
            pointer_type,
            false,
        )?
        .address_index;
        if additional_index == 0 {
            bounded_start
        } else {
            builder
                .ins()
                .iadd_imm(bounded_start, additional_index as i64)
        }
    };
    let offset = if element_byte_count == 1 {
        bounded
    } else {
        builder.ins().imul_imm(bounded, element_byte_count as i64)
    };
    Ok(builder.ins().iadd(array_pointer, offset))
}

#[derive(Clone, Copy)]
struct BoundedArrayIndex {
    address_index: Value,
    in_bounds: Option<Value>,
}

fn combine_optional_conditions(
    builder: &mut FunctionBuilder<'_>,
    lhs: Option<Value>,
    rhs: Option<Value>,
) -> Option<Value> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(builder.ins().band(lhs, rhs)),
        (Some(condition), None) | (None, Some(condition)) => Some(condition),
        (None, None) => None,
    }
}

fn bounded_array_index(
    builder: &mut FunctionBuilder<'_>,
    index: ComputedValue,
    layout: &NativeValueLayout,
    element_count: usize,
    pointer_type: ClifType,
    statically_in_bounds: bool,
) -> Result<BoundedArrayIndex, CompilerError> {
    let max_index = element_count - 1;
    if max_index as u128 > i64::MAX as u128 {
        return Err(CompilerError::UnsupportedType(
            "array dimensions larger than i64::MAX are unsupported".into(),
        ));
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let index = materialize_scalar(builder, index)?;
            let address_index = resize_integer_type_unsigned(builder, index, *scalar, pointer_type);
            if statically_in_bounds || scalar.mask() <= max_index as u64 {
                return Ok(BoundedArrayIndex {
                    address_index,
                    in_bounds: None,
                });
            }
            let in_bounds =
                builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, index, element_count as i64);
            let final_index = builder.ins().iconst(pointer_type, max_index as i64);
            Ok(BoundedArrayIndex {
                address_index: builder.ins().select(in_bounds, address_index, final_index),
                in_bounds: Some(in_bounds),
            })
        }
        NativeValueLayout::WideBits(wide) => {
            let address = expect_address(index)?;
            let low = load_wide_limb(builder, address, 0);
            let address_index = if pointer_type == types::I64 {
                low
            } else {
                builder.ins().ireduce(pointer_type, low)
            };
            if statically_in_bounds {
                return Ok(BoundedArrayIndex {
                    address_index,
                    in_bounds: None,
                });
            }
            let mut high = builder.ins().iconst(types::I64, 0);
            for limb in 1..wide.limb_count {
                let next = load_wide_limb(builder, address, limb);
                high = builder.ins().bor(high, next);
            }
            let high_is_zero = builder.ins().icmp_imm(IntCC::Equal, high, 0);
            let low_in_bounds =
                builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, low, element_count as i64);
            let in_bounds = builder.ins().band(high_is_zero, low_in_bounds);
            let final_index = builder.ins().iconst(pointer_type, max_index as i64);
            Ok(BoundedArrayIndex {
                address_index: builder.ins().select(in_bounds, address_index, final_index),
                in_bounds: Some(in_bounds),
            })
        }
        _ => Err(CompilerError::InvalidFunction(
            "array index is not bits-typed".into(),
        )),
    }
}

fn resize_integer_type_unsigned(
    builder: &mut FunctionBuilder<'_>,
    value: Value,
    from: ScalarLayout,
    to: ClifType,
) -> Value {
    if from.clif_type() == to {
        return value;
    }
    match from.byte_count.cmp(&(to.bytes() as usize)) {
        std::cmp::Ordering::Less => builder.ins().uextend(to, value),
        std::cmp::Ordering::Equal => value,
        std::cmp::Ordering::Greater => builder.ins().ireduce(to, value),
    }
}

fn materialized_destination(
    builder: &mut FunctionBuilder<'_>,
    node_ref: NodeRef,
    return_node: Option<NodeRef>,
    output_pointer: Value,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
) -> Result<Value, CompilerError> {
    if Some(node_ref) == return_node {
        return Ok(output_pointer);
    }
    let offset = scratch_plan
        .offsets
        .get(&node_ref)
        .cloned()
        .ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "materialized aggregate node {} has no scratch assignment",
                node_ref.index
            ))
        })?;
    Ok(pointer_at_offset(builder, scratch_pointer, offset))
}

/// Returns the shared zero-valued backing storage used by memory-backed gates.
fn gate_zero_pointer(
    builder: &mut FunctionBuilder<'_>,
    scratch_pointer: Value,
    scratch_plan: &ScratchPlan,
) -> Result<Value, CompilerError> {
    let offset = scratch_plan.gate_zero_offset.ok_or_else(|| {
        CompilerError::InvalidFunction("memory-backed gate has no zero scratch assignment".into())
    })?;
    Ok(pointer_at_offset(builder, scratch_pointer, offset))
}

fn pointer_at_offset(builder: &mut FunctionBuilder<'_>, pointer: Value, offset: usize) -> Value {
    if offset == 0 {
        pointer
    } else {
        builder.ins().iadd_imm(pointer, offset as i64)
    }
}

/// Load at most eight full SIMD chunks before the first store.
const INLINE_MEMORY_COPY_MAX_BYTE_COUNT: usize = 128;
// A 128-byte copy adds sixteen load/store instructions. Limit code growth
// in large unrolled functions by keeping only the smallest copies inline.
const INLINE_COPY_INSTRUCTION_LIMIT: usize = 1024;

#[derive(Clone, Copy)]
enum MemoryCopyOverlap {
    MayOverlap,
    NonOverlapping,
}

/// Emits an overlap-safe copy for one contiguous native storage region.
fn emit_memory_copy(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    source: Value,
    byte_count: usize,
) -> Result<(), CompilerError> {
    emit_memory_copy_with_overlap(
        builder,
        destination,
        source,
        byte_count,
        MemoryCopyOverlap::MayOverlap,
    )
}

/// Emits a copy for one contiguous native storage region known not to overlap.
fn emit_nonoverlapping_memory_copy(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    source: Value,
    byte_count: usize,
) -> Result<(), CompilerError> {
    emit_memory_copy_with_overlap(
        builder,
        destination,
        source,
        byte_count,
        MemoryCopyOverlap::NonOverlapping,
    )
}

/// Emits a fixed-size copy, inlining small regions and selecting the
/// appropriate libc helper for larger ones.
fn emit_memory_copy_with_overlap(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    source: Value,
    byte_count: usize,
    overlap: MemoryCopyOverlap,
) -> Result<(), CompilerError> {
    if byte_count == 0 {
        return Ok(());
    }
    if byte_count <= 32
        || (byte_count <= INLINE_MEMORY_COPY_MAX_BYTE_COUNT
            && builder.func.dfg.num_insts() < INLINE_COPY_INSTRUCTION_LIMIT)
    {
        return emit_inline_memory_copy(builder, destination, source, byte_count);
    }
    let pointer_type = builder.func.dfg.value_type(destination);
    debug_assert_eq!(pointer_type, builder.func.dfg.value_type(source));
    let byte_count = i64::try_from(byte_count).map_err(|_| {
        CompilerError::UnsupportedType("native aggregate copy exceeds i64::MAX bytes".into())
    })?;
    let mut signature = Signature::new(builder.func.signature.call_conv);
    signature.params.extend([
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
        AbiParam::new(pointer_type),
    ]);
    signature.returns.push(AbiParam::new(pointer_type));
    let signature = builder.import_signature(signature);
    let libcall = match overlap {
        MemoryCopyOverlap::MayOverlap => LibCall::Memmove,
        MemoryCopyOverlap::NonOverlapping => LibCall::Memcpy,
    };
    let copy = builder.import_function(ExtFuncData {
        name: ExternalName::LibCall(libcall),
        signature,
        colocated: false,
        patchable: false,
    });
    let byte_count = builder.ins().iconst(pointer_type, byte_count);
    builder.ins().call(copy, &[destination, source, byte_count]);
    Ok(())
}

/// Emits an overlap-safe fixed-size copy by loading every source chunk before
/// writing any destination chunk.
fn emit_inline_memory_copy(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    source: Value,
    byte_count: usize,
) -> Result<(), CompilerError> {
    debug_assert!(byte_count <= INLINE_MEMORY_COPY_MAX_BYTE_COUNT);
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    while offset < byte_count {
        let remaining = byte_count - offset;
        let ty = if remaining >= 16 {
            types::I8X16
        } else if remaining >= 8 {
            types::I64
        } else if remaining >= 4 {
            types::I32
        } else if remaining >= 2 {
            types::I16
        } else {
            types::I8
        };
        let chunk_offset = i32::try_from(offset).map_err(|_| {
            CompilerError::UnsupportedType("inline aggregate copy offset overflow".into())
        })?;
        chunks.push((
            chunk_offset,
            builder
                .ins()
                .load(ty, MemFlags::new(), source, chunk_offset),
        ));
        offset = offset.checked_add(ty.bytes() as usize).ok_or_else(|| {
            CompilerError::UnsupportedType("inline aggregate copy size overflow".into())
        })?;
    }
    for (offset, value) in chunks {
        builder
            .ins()
            .store(MemFlags::new(), value, destination, offset);
    }
    Ok(())
}

/// Emits a libc zero-fill for one contiguous native storage region.
fn emit_memory_zero(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    byte_count: usize,
) -> Result<(), CompilerError> {
    if byte_count == 0 {
        return Ok(());
    }
    let pointer_type = builder.func.dfg.value_type(destination);
    let byte_count = i64::try_from(byte_count).map_err(|_| {
        CompilerError::UnsupportedType("native aggregate zero-fill exceeds i64::MAX bytes".into())
    })?;
    let mut signature = Signature::new(builder.func.signature.call_conv);
    signature.params.extend([
        AbiParam::new(pointer_type),
        AbiParam::new(types::I32),
        AbiParam::new(pointer_type),
    ]);
    signature.returns.push(AbiParam::new(pointer_type));
    let signature = builder.import_signature(signature);
    let memset = builder.import_function(ExtFuncData {
        name: ExternalName::LibCall(LibCall::Memset),
        signature,
        colocated: false,
        patchable: false,
    });
    let zero = builder.ins().iconst(types::I32, 0);
    let byte_count = builder.ins().iconst(pointer_type, byte_count);
    builder.ins().call(memset, &[destination, zero, byte_count]);
    Ok(())
}

/// Emits one aggregate selection without recursively selecting every leaf.
fn emit_selected_memory_copy(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    condition: Value,
    true_source: Value,
    false_source: Option<Value>,
    byte_count: usize,
) -> Result<(), CompilerError> {
    if let Some(false_source) = false_source {
        let source = builder.ins().select(condition, true_source, false_source);
        return emit_memory_copy(builder, destination, source, byte_count);
    }

    let true_block = builder.create_block();
    let false_block = builder.create_block();
    let done_block = builder.create_block();
    builder
        .ins()
        .brif(condition, true_block, &[], false_block, &[]);

    builder.switch_to_block(true_block);
    emit_memory_copy(builder, destination, true_source, byte_count)?;
    builder.ins().jump(done_block, &[]);
    builder.seal_block(true_block);

    builder.switch_to_block(false_block);
    emit_memory_zero(builder, destination, byte_count)?;
    builder.ins().jump(done_block, &[]);
    builder.seal_block(false_block);

    builder.switch_to_block(done_block);
    builder.seal_block(done_block);
    Ok(())
}

fn load_value_from_storage(
    builder: &mut FunctionBuilder<'_>,
    pointer: Value,
    layout: &NativeValueLayout,
) -> ComputedValue {
    if layout.byte_count() == 0 {
        return zero_sized_computed_value(layout);
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let value = builder
                .ins()
                .load(scalar.clif_type(), MemFlags::new(), pointer, 0);
            ComputedValue::Scalar(mask_value(builder, value, *scalar))
        }
        NativeValueLayout::WideBits(_)
        | NativeValueLayout::Array { .. }
        | NativeValueLayout::Tuple { .. } => ComputedValue::Address(pointer),
        NativeValueLayout::Token => ComputedValue::ZeroSized,
    }
}

/// Returns a storage-backed value, deferring scalar loads until consumption.
fn deferred_value_from_storage(pointer: Value, layout: &NativeValueLayout) -> ComputedValue {
    if layout.byte_count() == 0 {
        return zero_sized_computed_value(layout);
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => ComputedValue::ScalarAddress {
            pointer,
            offset: 0,
            layout: *scalar,
        },
        NativeValueLayout::WideBits(_)
        | NativeValueLayout::Array { .. }
        | NativeValueLayout::Tuple { .. } => ComputedValue::Address(pointer),
        NativeValueLayout::Token => ComputedValue::ZeroSized,
    }
}

fn store_value_to_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    value: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    store_value_to_storage_with_overlap(
        builder,
        destination,
        value,
        layout,
        MemoryCopyOverlap::MayOverlap,
    )
}

/// Stores a non-negative `i64` value as one native bits value.
fn store_unsigned_i64_to_bits_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    value: Value,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(scalar) => {
            let widened_layout = ScalarLayout {
                bit_count: 64,
                byte_count: std::mem::size_of::<u64>(),
            };
            let value = resize_unsigned(builder, value, widened_layout, *scalar);
            let value = mask_value(builder, value, *scalar);
            builder.ins().store(MemFlags::new(), value, destination, 0);
        }
        NativeValueLayout::WideBits(wide) => {
            builder.ins().store(MemFlags::new(), value, destination, 0);
            let zero = builder.ins().iconst(types::I64, 0);
            for limb in 1..wide.limb_count {
                builder.ins().store(
                    MemFlags::new(),
                    zero,
                    destination,
                    (limb * std::mem::size_of::<u64>()) as i32,
                );
            }
        }
        NativeValueLayout::Array { .. }
        | NativeValueLayout::Tuple { .. }
        | NativeValueLayout::Token => {
            return Err(CompilerError::InvalidFunction(
                "unsigned integer destination is not bits-typed".into(),
            ));
        }
    }
    Ok(())
}

/// Stores a value when memory-backed source and destination regions are known
/// not to overlap.
fn store_nonoverlapping_value_to_storage(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    value: ComputedValue,
    layout: &NativeValueLayout,
) -> Result<(), CompilerError> {
    store_value_to_storage_with_overlap(
        builder,
        destination,
        value,
        layout,
        MemoryCopyOverlap::NonOverlapping,
    )
}

fn store_value_to_storage_with_overlap(
    builder: &mut FunctionBuilder<'_>,
    destination: Value,
    value: ComputedValue,
    layout: &NativeValueLayout,
    overlap: MemoryCopyOverlap,
) -> Result<(), CompilerError> {
    if layout.byte_count() == 0 {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(_) => {
            let value = materialize_scalar(builder, value)?;
            builder.ins().store(MemFlags::new(), value, destination, 0);
        }
        NativeValueLayout::WideBits(wide) => {
            let source = expect_address(value)?;
            for limb in 0..wide.limb_count {
                let offset = (limb * std::mem::size_of::<u64>()) as i32;
                let value = builder
                    .ins()
                    .load(types::I64, MemFlags::new(), source, offset);
                builder
                    .ins()
                    .store(MemFlags::new(), value, destination, offset);
            }
        }
        NativeValueLayout::Array { .. } | NativeValueLayout::Tuple { .. } => {
            let source = expect_address(value)?;
            emit_memory_copy_with_overlap(
                builder,
                destination,
                source,
                layout.byte_count(),
                overlap,
            )?;
        }
        NativeValueLayout::Token => {}
    }
    Ok(())
}

fn computed_value_for(
    values: &[Option<ComputedValue>],
    node_ref: NodeRef,
) -> Result<ComputedValue, CompilerError> {
    values
        .get(node_ref.index)
        .cloned()
        .flatten()
        .ok_or_else(|| {
            CompilerError::InvalidFunction(format!(
                "operand node {} was not lowered before its user",
                node_ref.index
            ))
        })
}

fn scalar_value_for(
    builder: &mut FunctionBuilder<'_>,
    values: &mut [Option<ComputedValue>],
    node_ref: NodeRef,
) -> Result<Value, CompilerError> {
    let value = materialize_scalar(builder, computed_value_for(values, node_ref)?)?;
    values[node_ref.index] = Some(ComputedValue::Scalar(value));
    Ok(value)
}

fn address_value_for(
    values: &[Option<ComputedValue>],
    node_ref: NodeRef,
) -> Result<Value, CompilerError> {
    expect_address(computed_value_for(values, node_ref)?)
}

fn materialize_scalar(
    builder: &mut FunctionBuilder<'_>,
    value: ComputedValue,
) -> Result<Value, CompilerError> {
    match value {
        ComputedValue::Scalar(value) => Ok(value),
        ComputedValue::ScalarAddress {
            pointer,
            offset,
            layout,
        } => {
            let (pointer, offset) = match i32::try_from(offset) {
                Ok(offset) => (pointer, offset),
                Err(_) => (pointer_at_offset(builder, pointer, offset), 0),
            };
            let value = builder
                .ins()
                .load(layout.clif_type(), MemFlags::new(), pointer, offset);
            Ok(mask_value(builder, value, layout))
        }
        ComputedValue::ScalarArrayIndex(value) => {
            materialize_deferred_scalar_array_index(builder, *value)
        }
        ComputedValue::ZeroSizedBits => Ok(builder.ins().iconst(types::I8, 0)),
        ComputedValue::Address(_) | ComputedValue::ZeroSized | ComputedValue::BlockResults(_) => {
            Err(CompilerError::InvalidFunction(
                "array value used as a scalar".into(),
            ))
        }
    }
}

fn expect_address(value: ComputedValue) -> Result<Value, CompilerError> {
    match value {
        ComputedValue::Address(value) => Ok(value),
        ComputedValue::Scalar(_)
        | ComputedValue::BlockResults(_)
        | ComputedValue::ScalarAddress { .. }
        | ComputedValue::ScalarArrayIndex(_)
        | ComputedValue::ZeroSizedBits
        | ComputedValue::ZeroSized => Err(CompilerError::InvalidFunction(
            "scalar value used as an array".into(),
        )),
    }
}

fn mask_value(builder: &mut FunctionBuilder<'_>, value: Value, layout: ScalarLayout) -> Value {
    if layout.bit_count == 0 {
        return builder.ins().iconst(layout.clif_type(), 0);
    }
    if layout.bit_count == layout.storage_bit_count() {
        value
    } else {
        builder.ins().band_imm(value, layout.mask() as i64)
    }
}

fn signed_value(builder: &mut FunctionBuilder<'_>, value: Value, layout: ScalarLayout) -> Value {
    if layout.bit_count == 0 {
        return builder.ins().iconst(layout.clif_type(), 0);
    }
    let padding = layout.storage_bit_count() - layout.bit_count;
    if padding == 0 {
        value
    } else {
        let shifted = builder.ins().ishl_imm(value, padding as i64);
        builder.ins().sshr_imm(shifted, padding as i64)
    }
}

fn resize_unsigned(
    builder: &mut FunctionBuilder<'_>,
    value: Value,
    from: ScalarLayout,
    to: ScalarLayout,
) -> Value {
    if to.bit_count == 0 {
        return builder.ins().iconst(to.clif_type(), 0);
    }
    if from.clif_type() == to.clif_type() {
        return value;
    }
    match from.byte_count.cmp(&to.byte_count) {
        std::cmp::Ordering::Less => builder.ins().uextend(to.clif_type(), value),
        std::cmp::Ordering::Equal => value,
        std::cmp::Ordering::Greater => builder.ins().ireduce(to.clif_type(), value),
    }
}

fn resize_signed(
    builder: &mut FunctionBuilder<'_>,
    value: Value,
    from: ScalarLayout,
    to: ScalarLayout,
) -> Value {
    if to.bit_count == 0 {
        return builder.ins().iconst(to.clif_type(), 0);
    }
    if from.clif_type() == to.clif_type() {
        return value;
    }
    match from.byte_count.cmp(&to.byte_count) {
        std::cmp::Ordering::Less => builder.ins().sextend(to.clif_type(), value),
        std::cmp::Ordering::Equal => value,
        std::cmp::Ordering::Greater => builder.ins().ireduce(to.clif_type(), value),
    }
}

fn unsupported_node(node: &ir::Node) -> CompilerError {
    CompilerError::UnsupportedNode(format!(
        "{} at node {} ({})",
        node.payload.get_operator(),
        node.text_id,
        node.ty
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use target_lexicon::{
        Architecture, BinaryFormat, DeploymentTarget, Environment, OperatingSystem, Vendor,
    };
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_utils::get_topological;

    fn parse_function(ir: &str) -> ir::Fn {
        Parser::new(ir)
            .parse_and_validate_package()
            .expect("test PIR should parse and validate")
            .get_fn("f")
            .expect("function f should exist")
            .clone()
    }

    fn assert_is_topological(function: &ir::Fn, order: &[NodeRef]) {
        let positions = order
            .iter()
            .enumerate()
            .map(|(position, node_ref)| (*node_ref, position))
            .collect::<HashMap<_, _>>();
        for node_ref in order {
            for operand in operands(&function.get_node(*node_ref).payload) {
                assert!(
                    positions[&operand] < positions[node_ref],
                    "operand {} should precede user {}",
                    operand.index,
                    node_ref.index
                );
            }
        }
    }

    fn peak_live_scalar_count(function: &ir::Fn, order: &[NodeRef]) -> usize {
        let is_scalar = function
            .nodes
            .iter()
            .map(|node| scheduling_is_scalar(&node.ty).unwrap())
            .collect::<Vec<_>>();
        let mut remaining_user_count = vec![0usize; function.nodes.len()];
        for node_ref in order {
            for operand in unique_operands(function, *node_ref) {
                remaining_user_count[operand.index] += 1;
            }
        }
        let mut live_weight = 0usize;
        let mut peak = 0usize;
        for node_ref in order {
            live_weight += usize::from(is_scalar[node_ref.index]);
            peak = peak.max(live_weight);
            for operand in unique_operands(function, *node_ref) {
                remaining_user_count[operand.index] -= 1;
                if is_scalar[operand.index] && remaining_user_count[operand.index] == 0 {
                    live_weight -= 1;
                }
            }
        }
        peak
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_call_to_local_helper_uses_full_address() {
        let mut module = JITModule::new(JITBuilder::new(default_libcall_names()).unwrap());
        let mut context = module.make_context();
        let helper = module
            .declare_function("helper", Linkage::Local, &context.func.signature)
            .unwrap();
        let ids = BTreeMap::from([("helper".to_string(), helper)]);
        let targets = declare_function_targets(&mut module, &mut context.func, &ids);

        let mut builder_context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let entry = builder.create_block();
        builder.switch_to_block(entry);
        builder.seal_block(entry);
        builder.ins().call(targets["helper"], &[]);
        builder.ins().return_(&[]);
        builder.finalize();

        // Check the relocation directly so the test is independent of where
        // the OS places executable allocations.
        let code = context
            .compile(module.isa(), &mut Default::default())
            .unwrap();
        let relocs = code.buffer.relocs();
        assert_eq!(relocs.len(), 1);
        assert_eq!(relocs[0].kind, cranelift_codegen::binemit::Reloc::Abs8);
    }

    #[test]
    fn package_clif_links_reachable_bodies_before_optimization() {
        let package = Parser::new(
            r#"package test

fn unused(x: bits[17] id=1) -> bits[17] {
  ret y: bits[17] = not(x, id=2)
}

fn diff(x: bits[17] id=3) -> bits[17] {
  one: bits[17] = literal(value=1, id=7)
  ret y: bits[17] = sub(x, one, id=4)
}

top fn f(xs: bits[17][3] id=5) -> bits[17][3] {
  ret ys: bits[17][3] = map(xs, to_apply=diff, id=6)
}
"#,
        )
        .parse_and_validate_package()
        .unwrap();
        let clif = lower_package_to_clif(&package).unwrap();
        let jit = PirFunctionCompiler::compile_package(&package).unwrap();
        assert_eq!(clif.scratch_bytes, jit.scratch_byte_count);
        assert_eq!(clif.functions.len(), 2);
        let caller = &clif.functions[&clif.entry];
        let callee_id = caller
            .layout
            .blocks()
            .flat_map(|block| caller.layout.block_insts(block))
            .find_map(|inst| {
                let cranelift_codegen::ir::InstructionData::Call { func_ref, .. } =
                    caller.dfg.insts[inst]
                else {
                    return None;
                };
                assert!(!caller.dfg.ext_funcs[func_ref].colocated);
                let ExternalName::User(name) = caller.dfg.ext_funcs[func_ref].name else {
                    return None;
                };
                let target = &caller.params.user_named_funcs()[name];
                assert_eq!(target.namespace, 0);
                Some(target.index)
            })
            .unwrap();
        assert_ne!(callee_id, clif.entry);
        let callee = &clif.functions[&callee_id];
        let block = callee.layout.entry_block().unwrap();
        assert!(
            callee
                .layout
                .block_insts(block)
                .any(|inst| callee.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Isub)
        );
    }

    #[test]
    fn finalized_clif_preserves_unoptimized_instructions() {
        let function = parse_function(
            r#"package test

fn f(x: bits[17] id=1) -> bits[17] {
  ret double: bits[17] = add(x, x, id=2)
}
"#,
        );
        let code = lower_to_clif(&function).unwrap();
        let clif = code.entry_function();
        cranelift_codegen::verify_function(clif, &settings::Flags::new(settings::builder()))
            .unwrap();
        let block = clif.layout.entry_block().unwrap();
        // PIR preserves x + x. Cranelift can turn it into a shift.
        assert!(clif.layout.block_insts(block).any(|inst| {
            clif.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Iadd
                && clif.dfg.value_type(clif.dfg.first_result(inst)) == types::I32
        }));
    }

    #[test]
    fn test_normalizes_apple_darwin_host_triple_to_macosx() {
        let triple = Triple {
            architecture: Architecture::X86_64,
            vendor: Vendor::Apple,
            operating_system: OperatingSystem::Darwin(Some(DeploymentTarget {
                major: 23,
                minor: 0,
                patch: 0,
            })),
            environment: Environment::Unknown,
            binary_format: BinaryFormat::Macho,
        };

        let normalized = normalize_host_aot_triple(triple.clone());

        assert_eq!(normalized.architecture, triple.architecture);
        assert_eq!(normalized.vendor, triple.vendor);
        assert_eq!(normalized.operating_system, OperatingSystem::MacOSX(None));
        assert_eq!(normalized.environment, triple.environment);
        assert_eq!(normalized.binary_format, triple.binary_format);
    }

    #[test]
    fn pressure_scheduler_delays_independent_parameter_chains() {
        let function = parse_function(
            r#"package test

fn f(a: bits[32] id=1, b: bits[32] id=2, c: bits[32] id=3, d: bits[32] id=4, e: bits[32] id=5) -> bits[32] {
  ab: bits[32] = add(a, b, id=6)
  cd: bits[32] = add(c, d, id=7)
  cde: bits[32] = add(cd, e, id=8)
  ret result: bits[32] = add(ab, cde, id=9)
}
"#,
        );
        let original = get_topological(&function)
            .into_iter()
            .filter(|node_ref| node_ref.index != 0)
            .collect::<Vec<_>>();
        let scheduled =
            reachable_scheduled_order(Body::Function(&function), NodeSchedule::PressureAware)
                .unwrap();
        assert_is_topological(&function, &scheduled);
        assert_eq!(
            scheduled,
            reachable_scheduled_order(Body::Function(&function), NodeSchedule::PressureAware)
                .unwrap()
        );
        assert!(
            peak_live_scalar_count(&function, &scheduled)
                < peak_live_scalar_count(&function, &original),
            "pressure-aware order should reduce the peak live scalar count"
        );
    }
}
