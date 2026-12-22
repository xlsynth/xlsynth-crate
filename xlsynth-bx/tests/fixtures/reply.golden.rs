// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    pub valid: bool,
    pub tag: u64,
    pub delta: i64,
    pub payload: ::xlsynth_pir::IrBits,
}

impl Reply {
    pub const BIT_COUNT: usize = 76;
    const WIDTHS: [usize; 4] = [1, 3, 5, 67];

    fn check_fields(
        fields: &[::xlsynth_pir::IrValue],
    ) -> ::core::result::Result<(), ::xlsynth_pir::ValueError> {
        if fields.len() != Self::WIDTHS.len() {
            return Err(::xlsynth_pir::ValueError("wrong field count for Reply".into()));
        }
        for (i, (field, width)) in fields.iter().zip(Self::WIDTHS).enumerate() {
            if field.bit_count()? != width {
                return Err(::xlsynth_pir::ValueError(format!(
                    "Reply field {i}: expected {width} bits"
                )));
            }
        }
        Ok(())
    }

    /// Encode the tuple expected by a struct-valued input port.
    pub fn to_ir_value(
        &self,
    ) -> ::core::result::Result<::xlsynth_pir::IrValue, ::xlsynth_pir::ValueError> {
        let fields = [
            ::xlsynth_pir::IrValue::bool(self.valid),
            ::xlsynth_pir::IrValue::make_ubits(3, self.tag)?,
            ::xlsynth_pir::IrValue::make_sbits(5, self.delta)?,
            ::xlsynth_pir::IrValue::from_bits(&self.payload),
        ];
        Self::check_fields(&fields)?;
        Ok(::xlsynth_pir::IrValue::Tuple(fields.into()))
    }

    /// Decode a tuple-valued output, checking every field width.
    pub fn from_ir_value(
        value: &::xlsynth_pir::IrValue,
    ) -> ::core::result::Result<Self, ::xlsynth_pir::ValueError> {
        let ::xlsynth_pir::IrValue::Tuple(fields) = value else {
            return Err(::xlsynth_pir::ValueError("expected a tuple for Reply".into()));
        };
        Self::check_fields(fields)?;
        Ok(Self {
            valid: fields[0].to_bool()?,
            tag: fields[1].to_u64()?,
            delta: fields[2].to_i64()?,
            payload: fields[3].to_bits()?,
        })
    }

    /// Pack lane zero at the least significant end of the bus.
    pub fn pack_lanes(
        lanes: &[Self],
    ) -> ::core::result::Result<::xlsynth_pir::IrBits, ::xlsynth_pir::ValueError> {
        let mut bits = ::std::vec::Vec::new();
        for lane in lanes {
            let value = lane.to_ir_value()?;
            ::xlsynth_pir::ir_value_utils::flatten_ir_value_to_lsb0_bits_for_type(
                &value, &value.type_(), &mut bits,
            ).map_err(::xlsynth_pir::ValueError)?;
        }
        Ok(::xlsynth_pir::IrBits::from_lsb_is_0(&bits))
    }

    /// Read one lane without decoding the other records on the bus.
    pub fn unpack_lane(
        bus: &::xlsynth_pir::IrBits,
        lane: usize,
    ) -> ::core::result::Result<Self, ::xlsynth_pir::ValueError> {
        let width = bus.get_bit_count();
        if !width.is_multiple_of(Self::BIT_COUNT) || lane >= width / Self::BIT_COUNT {
            return Err(::xlsynth_pir::ValueError(format!(
                "invalid Reply lane {lane} on a {width}-bit bus"
            )));
        }
        let mut end = (lane + 1) * Self::BIT_COUNT;
        let fields = Self::WIDTHS.map(|width| {
            end -= width;
            ::xlsynth_pir::IrValue::Bits(bus.width_slice(end as i64, width as i64))
        });
        Self::from_ir_value(&::xlsynth_pir::IrValue::Tuple(fields.into()))
    }
}
