// SPDX-License-Identifier: Apache-2.0
pub struct Write { data: u8 }
         pub struct Slot { write: Write }
         pub fn read(slots: Slot[2], index: u8) -> (Slot, u8) {
             let slot = slots[index];
             (slot, slot.write.data)
         }
