// SPDX-License-Identifier: Apache-2.0

//! Bind the top-level Cranelift signature to a matching Rust function pointer.

use std::mem::transmute;

use super::{AbiArgument, CallAbi};
use crate::{CompiledEntrypoint, CompilerError, NativeValueStorage, RawExecutionContext};

// Even a stateless block takes a table of output pointers. Functions
// receive a single result buffer using CompiledEntrypoint instead.
type StatelessBlockEntrypoint =
    unsafe extern "C" fn(*const *const u8, *const *mut u8, *mut u8, *mut RawExecutionContext);

// State pointers follow the fixed pointer-table signature. A settle only
// reads current state. A tick or commit also writes the next-state buffer.
// In-place state can appear alone or after the ordinary state pointers.
type OneStateEntrypoint<T> =
    unsafe extern "C" fn(*const *const u8, *const *mut u8, *mut u8, *mut RawExecutionContext, T);
type TwoStateEntrypoint = unsafe extern "C" fn(
    *const *const u8,
    *const *mut u8,
    *mut u8,
    *mut RawExecutionContext,
    *const u8,
    *mut u8,
);
type ThreeStateEntrypoint = unsafe extern "C" fn(
    *const *const u8,
    *const *mut u8,
    *mut u8,
    *mut RawExecutionContext,
    *const u8,
    *mut u8,
    *mut u8,
);

/// Finalized entrypoint with its corresponding calling convention.
pub(crate) enum NativeEntrypoint {
    Function(CompiledEntrypoint),
    StatelessBlock(StatelessBlockEntrypoint),
    Current(OneStateEntrypoint<*const u8>),
    InPlace(OneStateEntrypoint<*mut u8>),
    CurrentNext(TwoStateEntrypoint),
    CurrentInPlace(TwoStateEntrypoint),
    CurrentNextInPlace(ThreeStateEntrypoint),
}

/// Register buffers borrowed for one native call. The compiled signature
/// determines which buffers the schedule accesses.
pub(crate) struct RegisterBuffers<'a> {
    pub current: &'a NativeValueStorage,
    pub next: &'a mut NativeValueStorage,
    pub in_place: &'a mut NativeValueStorage,
}

impl NativeEntrypoint {
    /// Bind a finalized top-level symbol to its exact Rust call signature.
    ///
    /// # Safety
    /// The symbol must have been compiled with this ABI and must remain
    /// executable for as long as the entrypoint can be called.
    pub(crate) unsafe fn from_abi(code: *const u8, abi: &CallAbi) -> Result<Self, CompilerError> {
        if matches!(
            abi.arguments.as_slice(),
            [
                AbiArgument::InputTable,
                AbiArgument::OutputBuffer,
                AbiArgument::Scratch,
                AbiArgument::Context,
            ]
        ) {
            // SAFETY: only functions bind a single result buffer.
            return Ok(Self::Function(unsafe {
                transmute::<*const u8, CompiledEntrypoint>(code)
            }));
        }
        let [
            AbiArgument::InputTable,
            AbiArgument::OutputTable,
            AbiArgument::Scratch,
            AbiArgument::Context,
            state @ ..,
        ] = abi.arguments.as_slice()
        else {
            return Err(CompilerError::InvalidFunction(
                "invalid native entry arguments".into(),
            ));
        };
        // SAFETY: the suffix fixes the order and arity of the state pointers
        // after the four standard pointer arguments. All entries return void.
        unsafe {
            Ok(match state {
                [] => Self::StatelessBlock(transmute::<*const u8, StatelessBlockEntrypoint>(code)),
                [AbiArgument::CurrentState] => {
                    Self::Current(transmute::<*const u8, OneStateEntrypoint<*const u8>>(code))
                }
                [AbiArgument::InPlaceState] => {
                    Self::InPlace(transmute::<*const u8, OneStateEntrypoint<*mut u8>>(code))
                }
                [AbiArgument::CurrentState, AbiArgument::NextState] => {
                    Self::CurrentNext(transmute::<*const u8, TwoStateEntrypoint>(code))
                }
                [AbiArgument::CurrentState, AbiArgument::InPlaceState] => {
                    Self::CurrentInPlace(transmute::<*const u8, TwoStateEntrypoint>(code))
                }
                [
                    AbiArgument::CurrentState,
                    AbiArgument::NextState,
                    AbiArgument::InPlaceState,
                ] => Self::CurrentNextInPlace(transmute::<*const u8, ThreeStateEntrypoint>(code)),
                _ => {
                    return Err(CompilerError::InvalidFunction(
                        "invalid native state arguments".into(),
                    ));
                }
            })
        }
    }

    /// Invoke a function with one result buffer, even for a tuple result.
    ///
    /// # Safety
    /// The code must be live. The input table, input and result buffers,
    /// scratch, and context must satisfy the compiled function's layout and
    /// aliasing requirements for the duration of the call.
    pub(crate) unsafe fn invoke_function(
        &self,
        inputs: *const *const u8,
        output: *mut u8,
        scratch: *mut u8,
        context: *mut RawExecutionContext,
    ) -> Result<(), CompilerError> {
        let Self::Function(entry) = self else {
            return Err(CompilerError::InvalidArgument(
                "cannot invoke a block as a function".into(),
            ));
        };
        // SAFETY: from_abi checked the signature and the caller supplies the
        // matching buffers.
        unsafe { entry(inputs, output, scratch, context) };
        Ok(())
    }

    /// Invoke a block with per-output pointers and its required state regions.
    ///
    /// # Safety
    /// The code must be live. The pointer tables, buffers, scratch, and
    /// context must match the compiled block's layouts for the duration of
    /// the call. Writable storage must be disjoint from the other arguments.
    pub(crate) unsafe fn invoke_block(
        &self,
        inputs: *const *const u8,
        outputs: *const *mut u8,
        scratch: *mut u8,
        context: *mut RawExecutionContext,
        registers: RegisterBuffers<'_>,
    ) -> Result<(), CompilerError> {
        // SAFETY: the caller supplies the disjoint storage described above.
        // Each variant was bound to its exact signature in from_abi.
        unsafe {
            match self {
                Self::Function(_) => {
                    return Err(CompilerError::InvalidArgument(
                        "cannot invoke a function as a block".into(),
                    ));
                }
                Self::StatelessBlock(entry) => entry(inputs, outputs, scratch, context),
                Self::Current(entry) => entry(
                    inputs,
                    outputs,
                    scratch,
                    context,
                    registers.current.as_ptr(),
                ),
                Self::InPlace(entry) => entry(
                    inputs,
                    outputs,
                    scratch,
                    context,
                    registers.in_place.as_mut_ptr(),
                ),
                Self::CurrentNext(entry) => entry(
                    inputs,
                    outputs,
                    scratch,
                    context,
                    registers.current.as_ptr(),
                    registers.next.as_mut_ptr(),
                ),
                Self::CurrentInPlace(entry) => entry(
                    inputs,
                    outputs,
                    scratch,
                    context,
                    registers.current.as_ptr(),
                    registers.in_place.as_mut_ptr(),
                ),
                Self::CurrentNextInPlace(entry) => entry(
                    inputs,
                    outputs,
                    scratch,
                    context,
                    registers.current.as_ptr(),
                    registers.next.as_mut_ptr(),
                    registers.in_place.as_mut_ptr(),
                ),
            }
        }
        Ok(())
    }
}
