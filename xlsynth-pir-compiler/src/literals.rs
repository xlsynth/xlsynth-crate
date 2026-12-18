// SPDX-License-Identifier: Apache-2.0

//! Immutable native images for memory-backed PIR literals.

use std::collections::{BTreeMap, HashMap};

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{DataDescription, DataId, Module};

use super::{CompilerError, IrValue, NativeValueLayout, NativeValueStorage, PirModule};

/// Interns identical byte sequences across all functions in one module.
#[derive(Default)]
pub(super) struct LiteralPool {
    ids: HashMap<Box<[u8]>, DataId>,
}

impl LiteralPool {
    /// Reference a nonempty constant using a relocatable module symbol.
    pub(super) fn address(
        &mut self,
        module: &mut dyn PirModule,
        builder: &mut FunctionBuilder<'_>,
        layout: &NativeValueLayout,
        literal: &IrValue,
    ) -> Result<Value, CompilerError> {
        let storage = NativeValueStorage::from_ir_value(layout, literal)?;
        let bytes = &bytemuck::cast_slice::<u64, u8>(&storage.words)[..layout.byte_count()];
        let id = if let Some(&id) = self.ids.get(bytes) {
            id
        } else {
            // All invocations share this read-only, non-thread-local image.
            let id = module
                .declare_anonymous_data(false, false)
                .map_err(|error| CompilerError::Backend(error.to_string()))?;
            self.ids.insert(bytes.into(), id);
            id
        };
        let global = module.declare_pir_literal(id, builder.func);
        Ok(builder
            .ins()
            .global_value(module.target_config().pointer_type(), global))
    }

    /// Preserve declaration order for object emission and CLIF capture.
    pub(super) fn into_data(self) -> BTreeMap<u32, Box<[u8]>> {
        self.ids
            .into_iter()
            .map(|(bytes, id)| (id.as_u32(), bytes))
            .collect()
    }

    /// Transfer the images to Cranelift once all bodies have been lowered.
    pub(super) fn define(self, module: &mut impl Module) -> Result<(), CompilerError> {
        for (index, bytes) in self.into_data() {
            let mut data = DataDescription::new();
            // An image can serve different layouts. Match the alignment of
            // NativeValueStorage even when the first use needs less.
            data.set_align(std::mem::align_of::<u64>() as u64);
            data.define(bytes);
            module
                .define_data(DataId::from_u32(index), &data)
                .map_err(|error| CompilerError::Backend(error.to_string()))?;
        }
        Ok(())
    }
}
