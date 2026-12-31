// SPDX-License-Identifier: Apache-2.0

//! Check that walking the native signature recovers the logical bindings.
//! This runs once per compiled body, before any lowering trusts the indices.

use super::{
    ArgumentId, BufferRequirements, CallAbi, InputBuffer, InputLocation, InputSource,
    NativeArgument as Arg, NativeValueLayout, OutputDestination, OutputLocation,
    RegisterBufferLayout, RegisterField, RegisterStorage,
};

impl CallAbi {
    /// Check both directions in declaration order. Exact counts also reject
    /// extra physical bindings that no logical parameter or result references.
    pub(crate) fn verify(&self) -> Result<(), String> {
        let native = self.native();
        let (inputs, registers, outputs) = match self {
            Self::Function(f) => (f.parameters.len(), &[][..], 1),
            Self::Block(b) => (
                b.input_ports.len(),
                b.registers.as_slice(),
                b.output_ports.len(),
            ),
        };
        let in_place_count = registers
            .iter()
            .filter(|r| matches!(r, RegisterStorage::InPlace { .. }))
            .count();
        let input_count =
            inputs + usize::from(in_place_count != 0) + usize::from(!registers.is_empty());
        let params = &self.layouts().params;
        if params.len() != input_count {
            return Err("wrong number of input layouts".into());
        }
        let mut args = native.arguments.as_slice();
        let table = if let [Arg::InputTable(entries), rest @ ..] = args {
            if entries.len() != input_count {
                return Err("wrong input table length".into());
            }
            args = rest;
            Some(entries)
        } else {
            None
        };

        let mut shared_result = None;
        let mut state = None;
        let mut in_place = None;
        for (i, param) in params.iter().enumerate() {
            let id = ArgumentId(i);
            let (location, buffer) = if let Some(entries) = table {
                (
                    InputLocation::PointerTableEntry {
                        argument: ArgumentId(0),
                        index: i,
                    },
                    &entries[i],
                )
            } else {
                let Some((arg, rest)) = args.split_first() else {
                    return Err(format!("missing input {i}"));
                };
                args = rest;
                match arg {
                    Arg::Scalar { source, layout } if param.as_scalar() == Some(*layout) => {
                        self.verify_input(i, *source, InputLocation::ByValue(id))?;
                        continue;
                    }
                    Arg::InPlaceBuffer {
                        source,
                        destination,
                        requirements,
                    } => {
                        if shared_result.is_some()
                            || *requirements != BufferRequirements::from(param)
                        {
                            return Err(format!("inconsistent shared buffer at input {i}"));
                        }
                        self.verify_input(i, *source, InputLocation::ByPointer(id))?;
                        shared_result = Some((id, *destination));
                        continue;
                    }
                    Arg::InputBuffer(buffer) => (InputLocation::ByPointer(id), buffer),
                    _ => return Err(format!("expected data input at argument {i}")),
                }
            };
            let requirements = match buffer {
                InputBuffer::Value { requirements, .. } => *requirements,
                InputBuffer::CurrentState(bank) | InputBuffer::InPlace(bank) => bank.requirements,
            };
            if requirements != BufferRequirements::from(param) {
                return Err(format!("inconsistent buffer layout at input {i}"));
            }
            match buffer {
                InputBuffer::Value { source, .. } => self.verify_input(i, *source, location)?,
                InputBuffer::InPlace(bank) if in_place_count != 0 && i == inputs => {
                    in_place = Some((location, bank))
                }
                InputBuffer::CurrentState(bank)
                    if !registers.is_empty() && i + 1 == input_count =>
                {
                    state = Some((location, bank))
                }
                _ => return Err(format!("unexpected state bank at input {i}")),
            }
        }

        args = self.verify_results(args, outputs, shared_result)?;
        if let [Arg::Scratch(_), rest @ ..] = args {
            args = rest;
        } else if table.is_some() {
            return Err("table call is missing scratch".into());
        }
        if let [Arg::Context, rest @ ..] = args {
            args = rest;
        } else if table.is_some() {
            return Err("table call is missing the execution context".into());
        }

        if let Some((current, bank)) = state {
            let [Arg::NextState(next), rest @ ..] = args else {
                return Err("missing next state".into());
            };
            if bank != next {
                return Err("current and next register layouts disagree".into());
            }
            let next = ArgumentId(native.arguments.len() - args.len());
            verify_bank(
                bank,
                registers,
                registers.len() - in_place_count,
                |offset| RegisterStorage::Separate {
                    current,
                    next,
                    offset,
                },
            )?;
            args = rest;
        }
        if let Some((current, bank)) = in_place {
            verify_bank(bank, registers, in_place_count, |offset| {
                RegisterStorage::InPlace { current, offset }
            })?;
        }
        if !(args.is_empty() || matches!((self, args), (Self::Block(_), [Arg::EventBase]))) {
            return Err("unexpected trailing native arguments".into());
        }
        Ok(())
    }

    /// Consume the result buffer, if present, and check every result slot.
    fn verify_results<'a>(
        &self,
        args: &'a [Arg],
        outputs: usize,
        shared_result: Option<(ArgumentId, OutputDestination)>,
    ) -> Result<&'a [Arg], String> {
        let native = self.native();
        let result = &self.layouts().result;
        let block_fields = match (self, result) {
            (Self::Function(_), _) => None,
            (Self::Block(_), NativeValueLayout::Tuple { fields, .. })
                if fields.len() == outputs =>
            {
                Some(fields)
            }
            _ => return Err("result layout does not match block ports".into()),
        };
        if let Some((argument, destination)) = shared_result {
            // A block returns the port itself in the shared input, not
            // the tuple layout used for a separate packed output buffer.
            if outputs != 1 || !native.returns.is_empty() {
                return Err("shared storage requires a single buffered result".into());
            }
            let layout = block_fields.map_or(result, |fields| fields[0].layout.as_ref());
            if layout != &self.layouts().params[argument.0] {
                return Err("input and result layouts disagree for shared storage".into());
            }
            self.verify_output(0, destination, OutputLocation::ByPointer(argument))?;
            return Ok(args);
        }
        let argument = ArgumentId(native.arguments.len() - args.len());
        match args {
            [
                Arg::OutputBuffer {
                    destination,
                    requirements,
                },
                rest @ ..,
            ] if native.returns.is_empty() && matches!(self, Self::Function(_)) => {
                if *requirements != BufferRequirements::from(result) {
                    return Err("inconsistent result buffer layout".into());
                }
                self.verify_output(0, *destination, OutputLocation::ByPointer(argument))?;
                Ok(rest)
            }
            [
                Arg::PackedOutputBuffer {
                    fields,
                    requirements,
                },
                rest @ ..,
            ] if native.returns.is_empty() && matches!(self, Self::Block(_)) => {
                if fields.len() != outputs || *requirements != BufferRequirements::from(result) {
                    return Err("inconsistent packed result layout".into());
                }
                let layout = block_fields.ok_or("packed output requires a block")?;
                for (i, field) in fields.iter().enumerate() {
                    if field.offset != layout[i].offset {
                        return Err(format!("inconsistent packed offset for output {i}"));
                    }
                    self.verify_output(
                        i,
                        field.destination,
                        OutputLocation::BufferOffset {
                            argument,
                            offset: field.offset,
                        },
                    )?;
                }
                Ok(rest)
            }
            _ if !native.uses_pointer_table()
                && native.returns.len() == outputs
                && outputs <= 2 =>
            {
                for (i, ret) in native.returns.iter().enumerate() {
                    let layout = block_fields.map_or(result, |fields| &fields[i].layout);
                    if layout.as_scalar() != Some(ret.layout) || ret.layout.bit_count == 0 {
                        return Err(format!("inconsistent layout for native return {i}"));
                    }
                    self.verify_output(i, ret.destination, OutputLocation::NativeReturnValue(i))?;
                }
                Ok(args)
            }
            _ => Err("missing or incompatible result storage".into()),
        }
    }

    /// Match the argument's declared source and the source's actual location.
    fn verify_input(
        &self,
        i: usize,
        source: InputSource,
        location: InputLocation,
    ) -> Result<(), String> {
        let (expected, binding) = match self {
            Self::Function(f) => (InputSource::FunctionArgument(i), f.parameters.get(i)),
            Self::Block(b) => (InputSource::InputPort(i), b.input_ports.get(i)),
        };
        if expected != source || binding != Some(&location) {
            return Err(format!(
                "inconsistent binding for {expected:?}: {source:?} at {location:?}"
            ));
        }
        Ok(())
    }

    /// Results follow the logical order even when zero-sized fields share an
    /// offset.
    fn verify_output(
        &self,
        i: usize,
        destination: OutputDestination,
        location: OutputLocation,
    ) -> Result<(), String> {
        let (expected, binding) = match self {
            Self::Function(f) => (OutputDestination::FunctionResult, f.result),
            Self::Block(b) => (OutputDestination::OutputPort(i), b.output_ports[i]),
        };
        if expected != destination || binding != location {
            return Err(format!(
                "inconsistent binding for {expected:?}: {destination:?} at {location:?}"
            ));
        }
        Ok(())
    }
}

/// Register banks are subsequences of the logical register list. Walk each
/// once, including the fields of retained children in snapshot order.
fn verify_bank(
    bank: &RegisterBufferLayout,
    registers: &[RegisterStorage],
    count: usize,
    storage: impl Fn(usize) -> RegisterStorage,
) -> Result<(), String> {
    if bank.fields.len() != count {
        return Err("wrong number of register fields".into());
    }
    let mut previous = None;
    for &RegisterField {
        register_index,
        offset,
    } in &bank.fields
    {
        if previous.is_some_and(|i| i >= register_index)
            || offset > bank.requirements.byte_count
            || registers.get(register_index) != Some(&storage(offset))
        {
            return Err(format!(
                "inconsistent storage for register {register_index}"
            ));
        }
        previous = Some(register_index);
    }
    Ok(())
}
