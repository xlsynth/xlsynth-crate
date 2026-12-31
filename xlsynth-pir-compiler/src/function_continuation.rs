// SPDX-License-Identifier: Apache-2.0

//! Reusable native storage for repeated calls to a compiled PIR function.

use std::mem::{align_of, size_of};
use std::ptr;

use xlsynth_pir::IrValue;

use crate::{
    CompiledFunction, CompilerError, ExecutionContext, ExecutionOptions, ExecutionResult,
    NativeEntrypoint, NativeValueLayout, NativeValueStorage,
};

/// One caller's inputs, result, scratch and events. All inputs start at zero
/// and persist between runs. Each continuation borrows the compiled function
/// and owns its mutable storage.
pub struct FunctionContinuation<'jit> {
    function: &'jit CompiledFunction,
    inputs: Vec<NativeValueStorage>,
    output: NativeValueStorage,
    pointers: Vec<*const u8>,
    // Mutable byte access invalidates a pointer until the next width check.
    pending: Vec<usize>,
    scratch: Vec<u64>,
    context: ExecutionContext<'jit>,
    has_result: bool,
}

impl CompiledFunction {
    /// Allocate reusable buffers with the event options of
    /// [`Self::run_ir_values`].
    pub fn new_continuation(&self) -> FunctionContinuation<'_> {
        self.new_continuation_with_options(ExecutionOptions::default())
    }

    /// Allocate independent execution storage while sharing compiled code.
    pub fn new_continuation_with_options(
        &self,
        options: ExecutionOptions,
    ) -> FunctionContinuation<'_> {
        assert!(self.scratch_alignment() <= align_of::<u64>());
        let inputs: Vec<_> = self
            .param_layouts()
            .iter()
            .map(NativeValueStorage::zeroed)
            .collect();
        let pointers = inputs.iter().map(NativeValueStorage::as_ptr).collect();
        FunctionContinuation {
            function: self,
            inputs,
            output: NativeValueStorage::zeroed(self.result_layout()),
            pointers,
            pending: Vec::with_capacity(self.param_layouts().len()),
            scratch: vec![0; self.scratch_byte_count().div_ceil(size_of::<u64>())],
            context: ExecutionContext::new_with_options(self.metadata(), options),
            has_result: false,
        }
    }

    fn input_layout(&self, index: usize) -> Result<&NativeValueLayout, CompilerError> {
        self.param_layouts().get(index).ok_or_else(|| {
            CompilerError::InvalidArgument(format!("invalid function input {index}"))
        })
    }
}

impl FunctionContinuation<'_> {
    /// Replace one input by copying its typed value into the existing buffer.
    pub fn set_input(&mut self, index: usize, value: &IrValue) -> Result<(), CompilerError> {
        let layout = self.function.input_layout(index)?;
        // Typed writes use Vec::as_mut_ptr without resizing or borrowing a
        // mutable slice, so they preserve the cached input pointer.
        self.inputs[index].write_ir_value(layout, value)?;
        self.has_result = false;
        Ok(())
    }

    /// Edit an input in its native layout, including any tuple padding.
    /// A mutable borrow invalidates the previous result. The next run checks
    /// that unused high bits of each edited value are zero.
    pub fn input_buffer_mut(&mut self, index: usize) -> Result<&mut [u8], CompilerError> {
        let layout = self.function.input_layout(index)?;
        self.has_result = false;
        if !self.pointers[index].is_null() {
            self.pointers[index] = ptr::null();
            self.pending.push(index);
        }
        Ok(&mut bytemuck::cast_slice_mut(&mut self.inputs[index].words)[..layout.byte_count()])
    }

    /// Evaluate the current inputs and return only this call's events.
    /// An assertion failure is reported in the events, as for
    /// [`CompiledFunction::run_ir_values_with_events`].
    pub fn run(&mut self) -> Result<ExecutionResult, CompilerError> {
        self.has_result = false;
        while let Some(&index) = self.pending.last() {
            let layout = &self.function.param_layouts()[index];
            let input = &self.inputs[index];
            validate_input(
                layout,
                &bytemuck::cast_slice(&input.words)[..layout.byte_count()],
            )?;
            self.pointers[index] = input.as_ptr();
            self.pending.pop();
        }
        let NativeEntrypoint::Function(entry) = self.function.code.entrypoint else {
            unreachable!("compiled function must have a function entrypoint")
        };
        let has_events = !self.function.metadata().event_sites.is_empty();
        if has_events {
            self.context.clear();
        }
        // SAFETY: the compiled code outlives this continuation. Separate
        // allocations match the function's native layouts and never resize.
        // After mutable byte access, the input is checked and its cached
        // pointer is refreshed before the call.
        unsafe {
            entry(
                self.pointers.as_ptr(),
                self.output.as_mut_ptr(),
                self.scratch.as_mut_ptr().cast(),
                &mut self.context.raw_context(),
            );
        }
        self.has_result = true;
        Ok(if has_events {
            self.context.result()
        } else {
            ExecutionResult::default()
        })
    }

    /// Copy the latest result into an owned PIR value.
    pub fn result(&self) -> Result<IrValue, CompilerError> {
        self.result_storage()?
            .to_ir_value(self.function.result_layout())
    }

    /// Borrow the latest result in its native layout without copying it.
    pub fn result_buffer(&self) -> Result<&[u8], CompilerError> {
        let bytes = bytemuck::cast_slice(&self.result_storage()?.words);
        Ok(&bytes[..self.function.result_layout().byte_count()])
    }

    /// Only expose results computed from the current inputs.
    fn result_storage(&self) -> Result<&NativeValueStorage, CompilerError> {
        if !self.has_result {
            return Err(CompilerError::InvalidArgument(
                "run the function after setting its inputs before reading the result".into(),
            ));
        }
        Ok(&self.output)
    }
}

/// Native byte edits can introduce high bits that typed values cannot.
/// Check only edited inputs, skipping padding and zero-sized fields.
fn validate_input(layout: &NativeValueLayout, bytes: &[u8]) -> Result<(), CompilerError> {
    if bytes.is_empty() {
        return Ok(());
    }
    match layout {
        NativeValueLayout::Scalar(s) => {
            let value = match s.byte_count {
                1 => u64::from(bytes[0]),
                2 => u64::from(bytemuck::pod_read_unaligned::<u16>(bytes)),
                4 => u64::from(bytemuck::pod_read_unaligned::<u32>(bytes)),
                8 => bytemuck::pod_read_unaligned::<u64>(bytes),
                _ => unreachable!("nonempty scalar carrier"),
            };
            s.validate_value(value)?;
        }
        NativeValueLayout::WideBits(wide) => {
            let high =
                bytemuck::pod_read_unaligned::<u64>(&bytes[bytes.len() - size_of::<u64>()..]);
            if high & !wide.high_mask() != 0 {
                return Err(CompilerError::InvalidArgument(format!(
                    "nonzero high bits above bits[{}]",
                    wide.bit_count
                )));
            }
        }
        NativeValueLayout::Array { element, .. } => {
            // An edit to a full-width scalar array needs no scan.
            if element
                .as_scalar()
                .is_some_and(|s| s.bit_count == s.storage_bit_count())
            {
                return Ok(());
            }
            for slot in bytes.chunks_exact(element.byte_count()) {
                validate_input(element, slot)?;
            }
        }
        NativeValueLayout::Tuple { fields, .. } => {
            for field in fields {
                validate_input(
                    &field.layout,
                    &bytes[field.offset..field.offset + field.layout.byte_count()],
                )?;
            }
        }
        NativeValueLayout::Token => unreachable!("token storage is empty"),
    }
    Ok(())
}
