// SPDX-License-Identifier: Apache-2.0

//! Bind the top-level Cranelift signature to a matching Rust function pointer.

use std::mem::transmute;

use super::{AbiArgument, CallAbi, ResultStorage};
use crate::{CompiledEntrypoint, CompilerError, NativeValueStorage, RawExecutionContext};

// State pointers follow the fixed pointer-table signature. A settle only
// reads current state. A tick or commit also writes the next-state buffer.
// In-place state can appear alone or after the ordinary state pointers.
type OneStateEntrypoint<T> =
    unsafe extern "C" fn(*const *const u8, *mut u8, *mut u8, *mut RawExecutionContext, T);
type TwoStateEntrypoint = unsafe extern "C" fn(
    *const *const u8,
    *mut u8,
    *mut u8,
    *mut RawExecutionContext,
    *const u8,
    *mut u8,
);
type ThreeStateEntrypoint = unsafe extern "C" fn(
    *const *const u8,
    *mut u8,
    *mut u8,
    *mut RawExecutionContext,
    *const u8,
    *mut u8,
    *mut u8,
);

/// Finalized entrypoint with its corresponding calling convention.
pub(crate) enum NativeEntrypoint {
    Function(CompiledEntrypoint),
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
    pub(crate) unsafe fn from_abi(
        code: *const u8,
        abi: &CallAbi<'_>,
    ) -> Result<Self, CompilerError> {
        let (
            ResultStorage::OutputBuffer { .. },
            [
                AbiArgument::Inputs,
                AbiArgument::Output,
                AbiArgument::Scratch,
                AbiArgument::Context,
                state @ ..,
            ],
        ) = (&abi.result_storage, abi.arguments.as_slice())
        else {
            return Err(CompilerError::InvalidFunction(
                "invalid native entry arguments".into(),
            ));
        };
        // SAFETY: the suffix fixes the order and arity of the state pointers
        // after the four standard pointer arguments. All entries return void.
        unsafe {
            Ok(match state {
                [] => Self::Function(transmute::<*const u8, CompiledEntrypoint>(code)),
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

    /// Pass only the register regions requested by this schedule.
    ///
    /// # Safety
    /// The generated code must still be live. Every argument must match the
    /// compiled layout and the state buffers must be disjoint.
    pub(crate) unsafe fn invoke(
        &self,
        inputs: *const *const u8,
        output: *mut u8,
        scratch: *mut u8,
        context: *mut RawExecutionContext,
        registers: Option<RegisterBuffers<'_>>,
    ) -> Result<(), CompilerError> {
        // SAFETY: the caller supplies the disjoint storage described above.
        // Each variant was bound to its exact signature in from_abi.
        unsafe {
            match (self, registers) {
                (Self::Function(entry), _) => entry(inputs, output, scratch, context),
                (Self::Current(entry), Some(r)) => {
                    entry(inputs, output, scratch, context, r.current.as_ptr())
                }
                (Self::InPlace(entry), Some(r)) => {
                    entry(inputs, output, scratch, context, r.in_place.as_mut_ptr())
                }
                (Self::CurrentNext(entry), Some(r)) => entry(
                    inputs,
                    output,
                    scratch,
                    context,
                    r.current.as_ptr(),
                    r.next.as_mut_ptr(),
                ),
                (Self::CurrentInPlace(entry), Some(r)) => entry(
                    inputs,
                    output,
                    scratch,
                    context,
                    r.current.as_ptr(),
                    r.in_place.as_mut_ptr(),
                ),
                (Self::CurrentNextInPlace(entry), Some(r)) => entry(
                    inputs,
                    output,
                    scratch,
                    context,
                    r.current.as_ptr(),
                    r.next.as_mut_ptr(),
                    r.in_place.as_mut_ptr(),
                ),
                (_, None) => {
                    return Err(CompilerError::InvalidArgument(
                        "missing block register buffers".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
