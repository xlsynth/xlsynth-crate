// SPDX-License-Identifier: Apache-2.0

//! BX standard library blocks, DSLX functions, and proof helpers.
//!
//! Use [`export_sources`] to make the embedded sources available to the BX
//! importer without depending on the machine where the binary was built.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

pub const MODULES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/modules");

/// Returns the build-time source directory, which may not exist after
/// installation.
pub fn modules_dir() -> &'static Path {
    Path::new(MODULES_DIR)
}

/// Writes all `.bx` and `.x` files directly into `output_dir`, creating parents
/// as needed. The directory must be new or empty.
pub fn export_sources(output_dir: &Path) -> io::Result<()> {
    fs::create_dir_all(output_dir)?;
    if fs::read_dir(output_dir)?.next().transpose()?.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::DirectoryNotEmpty,
            "output directory is not empty",
        ));
    }
    for &(name, source) in SOURCES {
        fs::File::create_new(output_dir.join(name))?.write_all(source.as_bytes())?;
    }
    Ok(())
}

// Keep the export manifest, embedded constants and build-time paths in sync.
macro_rules! library_sources {
    ($($file:literal => $source:ident, $path:ident;)+) => {
        $(
            #[doc = concat!("Embedded contents of `", $file, "`.")]
            pub const $source: &str = include_str!(concat!("../modules/", $file));

            #[doc = concat!("Build-time source path for `", $file, "`.")]
            pub fn $path() -> &'static Path {
                Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/modules/", $file))
            }
        )+

        const SOURCES: &[(&str, &str)] = &[$(($file, $source)),+];
    };
}

library_sources! {
    "add_seq_variants.x" => ADD_SEQ_VARIANTS_DSLX, add_seq_variants_path;
    "add_variants.x" => ADD_VARIANTS_DSLX, add_variants_path;
    "arb_fixed.x" => ARB_FIXED_DSLX, arb_fixed_path;
    "arb_grant_hold.x" => ARB_GRANT_HOLD_DSLX, arb_grant_hold_path;
    "arb_grant_hold_block.bx" => ARB_GRANT_HOLD_BLOCK_BX, arb_grant_hold_block_path;
    "arb_lru.x" => ARB_LRU_DSLX, arb_lru_path;
    "arb_lru_block.bx" => ARB_LRU_BLOCK_BX, arb_lru_block_path;
    "arb_multi_rr.x" => ARB_MULTI_RR_DSLX, arb_multi_rr_path;
    "arb_multi_rr_block.bx" => ARB_MULTI_RR_BLOCK_BX, arb_multi_rr_block_path;
    "arb_pri_rr.x" => ARB_PRI_RR_DSLX, arb_pri_rr_path;
    "arb_pri_rr_block.bx" => ARB_PRI_RR_BLOCK_BX, arb_pri_rr_block_path;
    "arb_rr.x" => ARB_RR_DSLX, arb_rr_path;
    "arb_rr_block.bx" => ARB_RR_BLOCK_BX, arb_rr_block_path;
    "arb_weight.x" => ARB_WEIGHT_DSLX, arb_weight_path;
    "arb_weighted_lru.x" => ARB_WEIGHTED_LRU_DSLX, arb_weighted_lru_path;
    "arb_weighted_lru_block.bx" => ARB_WEIGHTED_LRU_BLOCK_BX, arb_weighted_lru_block_path;
    "arb_weighted_rr.x" => ARB_WEIGHTED_RR_DSLX, arb_weighted_rr_path;
    "arb_weighted_rr_block.bx" => ARB_WEIGHTED_RR_BLOCK_BX, arb_weighted_rr_block_path;
    "bin2onehot.x" => BIN2ONEHOT_DSLX, bin2onehot_path;
    "bit_scans.x" => BIT_SCANS_DSLX, bit_scans_path;
    "clz_variants.x" => CLZ_VARIANTS_DSLX, clz_variants_path;
    "counter.x" => COUNTER_DSLX, counter_path;
    "counter_block.bx" => COUNTER_BLOCK_BX, counter_block_path;
    "counter_decr.x" => COUNTER_DECR_DSLX, counter_decr_path;
    "counter_decr_block.bx" => COUNTER_DECR_BLOCK_BX, counter_decr_block_path;
    "counter_incr.x" => COUNTER_INCR_DSLX, counter_incr_path;
    "counter_incr_block.bx" => COUNTER_INCR_BLOCK_BX, counter_incr_block_path;
    "countones.x" => COUNTONES_DSLX, countones_path;
    "credit_counter.x" => CREDIT_COUNTER_DSLX, credit_counter_path;
    "credit_counter_block.bx" => CREDIT_COUNTER_BLOCK_BX, credit_counter_block_path;
    "credit_receiver.x" => CREDIT_RECEIVER_DSLX, credit_receiver_path;
    "credit_receiver_block.bx" => CREDIT_RECEIVER_BLOCK_BX, credit_receiver_block_path;
    "credit_sender.x" => CREDIT_SENDER_DSLX, credit_sender_path;
    "credit_sender_block.bx" => CREDIT_SENDER_BLOCK_BX, credit_sender_block_path;
    "credit_sender_vc.x" => CREDIT_SENDER_VC_DSLX, credit_sender_vc_path;
    "credit_sender_vc_block.bx" => CREDIT_SENDER_VC_BLOCK_BX, credit_sender_vc_block_path;
    "csr_demux.x" => CSR_DEMUX_DSLX, csr_demux_path;
    "csr_demux_block.bx" => CSR_DEMUX_BLOCK_BX, csr_demux_block_path;
    "csr_mem_interface.x" => CSR_MEM_INTERFACE_DSLX, csr_mem_interface_path;
    "csr_mem_interface_block.bx" => CSR_MEM_INTERFACE_BLOCK_BX, csr_mem_interface_block_path;
    "delay.x" => DELAY_DSLX, delay_path;
    "delay_block.bx" => DELAY_BLOCK_BX, delay_block_path;
    "delay_shift_reg.x" => DELAY_SHIFT_REG_DSLX, delay_shift_reg_path;
    "delay_shift_reg_block.bx" => DELAY_SHIFT_REG_BLOCK_BX, delay_shift_reg_block_path;
    "delay_valid.x" => DELAY_VALID_DSLX, delay_valid_path;
    "delay_valid_block.bx" => DELAY_VALID_BLOCK_BX, delay_valid_block_path;
    "delay_valid_nr_block.bx" => DELAY_VALID_NR_BLOCK_BX, delay_valid_nr_block_path;
    "demux_addr_decode.x" => DEMUX_ADDR_DECODE_DSLX, demux_addr_decode_path;
    "demux_bin.x" => DEMUX_BIN_DSLX, demux_bin_path;
    "demux_onehot.x" => DEMUX_ONEHOT_DSLX, demux_onehot_path;
    "ecc_secded_decoder.x" => ECC_SECDED_DECODER_DSLX, ecc_secded_decoder_path;
    "ecc_secded_decoder_block.bx" => ECC_SECDED_DECODER_BLOCK_BX, ecc_secded_decoder_block_path;
    "ecc_secded_encoder.x" => ECC_SECDED_ENCODER_DSLX, ecc_secded_encoder_path;
    "ecc_secded_encoder_block.bx" => ECC_SECDED_ENCODER_BLOCK_BX, ecc_secded_encoder_block_path;
    "ecc_secded_parity.x" => ECC_SECDED_PARITY_DSLX, ecc_secded_parity_path;
    "ecc_sed_decoder.x" => ECC_SED_DECODER_DSLX, ecc_sed_decoder_path;
    "ecc_sed_decoder_block.bx" => ECC_SED_DECODER_BLOCK_BX, ecc_sed_decoder_block_path;
    "ecc_sed_encoder.x" => ECC_SED_ENCODER_DSLX, ecc_sed_encoder_path;
    "ecc_sed_encoder_block.bx" => ECC_SED_ENCODER_BLOCK_BX, ecc_sed_encoder_block_path;
    "fifo_ctrl_1r1w.x" => FIFO_CTRL_1R1W_DSLX, fifo_ctrl_1r1w_path;
    "fifo_ctrl_1r1w_block.bx" => FIFO_CTRL_1R1W_BLOCK_BX, fifo_ctrl_1r1w_block_path;
    "fifo_ctrl_1r1w_push_credit.x" =>
        FIFO_CTRL_1R1W_PUSH_CREDIT_DSLX, fifo_ctrl_1r1w_push_credit_path;
    "fifo_ctrl_1r1w_push_credit_block.bx" =>
        FIFO_CTRL_1R1W_PUSH_CREDIT_BLOCK_BX, fifo_ctrl_1r1w_push_credit_block_path;
    "fifo_flops.x" => FIFO_FLOPS_DSLX, fifo_flops_path;
    "fifo_flops_block.bx" => FIFO_FLOPS_BLOCK_BX, fifo_flops_block_path;
    "fifo_flops_push_credit.x" => FIFO_FLOPS_PUSH_CREDIT_DSLX, fifo_flops_push_credit_path;
    "fifo_flops_push_credit_block.bx" =>
        FIFO_FLOPS_PUSH_CREDIT_BLOCK_BX, fifo_flops_push_credit_block_path;
    "fifo_flops_typed.bx" => FIFO_FLOPS_TYPED_BX, fifo_flops_typed_path;
    "fifo_shared_pop_ctrl_credit_block.bx" =>
        FIFO_SHARED_POP_CTRL_CREDIT_BLOCK_BX, fifo_shared_pop_ctrl_credit_block_path;
    "fifo_shared_pop_ctrl_credit_ext_arbiter.x" =>
        FIFO_SHARED_POP_CTRL_CREDIT_EXT_ARBITER_DSLX, fifo_shared_pop_ctrl_credit_ext_arbiter_path;
    "fifo_shared_pop_ctrl_credit_ext_arbiter_block.bx" =>
        FIFO_SHARED_POP_CTRL_CREDIT_EXT_ARBITER_BLOCK_BX, fifo_shared_pop_ctrl_credit_ext_arbiter_block_path;
    "fifo_staging_buffer.x" => FIFO_STAGING_BUFFER_DSLX, fifo_staging_buffer_path;
    "fifo_staging_buffer_block.bx" => FIFO_STAGING_BUFFER_BLOCK_BX, fifo_staging_buffer_block_path;
    "flow_arb_fixed.x" => FLOW_ARB_FIXED_DSLX, flow_arb_fixed_path;
    "flow_arb_fixed_block.bx" => FLOW_ARB_FIXED_BLOCK_BX, flow_arb_fixed_block_path;
    "flow_arb_lru.x" => FLOW_ARB_LRU_DSLX, flow_arb_lru_path;
    "flow_arb_lru_block.bx" => FLOW_ARB_LRU_BLOCK_BX, flow_arb_lru_block_path;
    "flow_arb_rr.x" => FLOW_ARB_RR_DSLX, flow_arb_rr_path;
    "flow_arb_rr_block.bx" => FLOW_ARB_RR_BLOCK_BX, flow_arb_rr_block_path;
    "flow_buffer_block.bx" => FLOW_BUFFER_BLOCK_BX, flow_buffer_block_path;
    "flow_burst_mux_core.x" => FLOW_BURST_MUX_CORE_DSLX, flow_burst_mux_core_path;
    "flow_burst_mux_core_stable.x" =>
        FLOW_BURST_MUX_CORE_STABLE_DSLX, flow_burst_mux_core_stable_path;
    "flow_burst_mux_core_stable_block.bx" =>
        FLOW_BURST_MUX_CORE_STABLE_BLOCK_BX, flow_burst_mux_core_stable_block_path;
    "flow_burst_mux_fixed.x" => FLOW_BURST_MUX_FIXED_DSLX, flow_burst_mux_fixed_path;
    "flow_burst_mux_fixed_block.bx" => FLOW_BURST_MUX_FIXED_BLOCK_BX, flow_burst_mux_fixed_block_path;
    "flow_burst_mux_fixed_stable.x" =>
        FLOW_BURST_MUX_FIXED_STABLE_DSLX, flow_burst_mux_fixed_stable_path;
    "flow_burst_mux_fixed_stable_block.bx" =>
        FLOW_BURST_MUX_FIXED_STABLE_BLOCK_BX, flow_burst_mux_fixed_stable_block_path;
    "flow_burst_mux_lru.x" => FLOW_BURST_MUX_LRU_DSLX, flow_burst_mux_lru_path;
    "flow_burst_mux_lru_block.bx" => FLOW_BURST_MUX_LRU_BLOCK_BX, flow_burst_mux_lru_block_path;
    "flow_burst_mux_lru_stable.x" =>
        FLOW_BURST_MUX_LRU_STABLE_DSLX, flow_burst_mux_lru_stable_path;
    "flow_burst_mux_lru_stable_block.bx" =>
        FLOW_BURST_MUX_LRU_STABLE_BLOCK_BX, flow_burst_mux_lru_stable_block_path;
    "flow_burst_mux_rr.x" => FLOW_BURST_MUX_RR_DSLX, flow_burst_mux_rr_path;
    "flow_burst_mux_rr_block.bx" => FLOW_BURST_MUX_RR_BLOCK_BX, flow_burst_mux_rr_block_path;
    "flow_burst_mux_rr_stable.x" =>
        FLOW_BURST_MUX_RR_STABLE_DSLX, flow_burst_mux_rr_stable_path;
    "flow_burst_mux_rr_stable_block.bx" =>
        FLOW_BURST_MUX_RR_STABLE_BLOCK_BX, flow_burst_mux_rr_stable_block_path;
    "flow_demux_select.x" => FLOW_DEMUX_SELECT_DSLX, flow_demux_select_path;
    "flow_demux_select_block.bx" => FLOW_DEMUX_SELECT_BLOCK_BX, flow_demux_select_block_path;
    "flow_demux_select_unstable.x" =>
        FLOW_DEMUX_SELECT_UNSTABLE_DSLX, flow_demux_select_unstable_path;
    "flow_demux_select_unstable_block.bx" =>
        FLOW_DEMUX_SELECT_UNSTABLE_BLOCK_BX, flow_demux_select_unstable_block_path;
    "flow_deserializer.x" => FLOW_DESERIALIZER_DSLX, flow_deserializer_path;
    "flow_deserializer_block.bx" => FLOW_DESERIALIZER_BLOCK_BX, flow_deserializer_block_path;
    "flow_fork.x" => FLOW_FORK_DSLX, flow_fork_path;
    "flow_fork_lockstep.x" => FLOW_FORK_LOCKSTEP_DSLX, flow_fork_lockstep_path;
    "flow_fork_lockstep_block.bx" => FLOW_FORK_LOCKSTEP_BLOCK_BX, flow_fork_lockstep_block_path;
    "flow_fork_select_multihot.x" => FLOW_FORK_SELECT_MULTIHOT_DSLX, flow_fork_select_multihot_path;
    "flow_fork_select_multihot_pending_block.bx" =>
        FLOW_FORK_SELECT_MULTIHOT_PENDING_BLOCK_BX, flow_fork_select_multihot_pending_block_path;
    "flow_fork_select_multihot_pending_ctrl.x" =>
        FLOW_FORK_SELECT_MULTIHOT_PENDING_CTRL_DSLX, flow_fork_select_multihot_pending_ctrl_path;
    "flow_join.x" => FLOW_JOIN_DSLX, flow_join_path;
    "flow_join_lockstep.x" => FLOW_JOIN_LOCKSTEP_DSLX, flow_join_lockstep_path;
    "flow_join_lockstep_block.bx" => FLOW_JOIN_LOCKSTEP_BLOCK_BX, flow_join_lockstep_block_path;
    "flow_join_select_multihot.x" => FLOW_JOIN_SELECT_MULTIHOT_DSLX, flow_join_select_multihot_path;
    "flow_mux_core_stable.x" => FLOW_MUX_CORE_STABLE_DSLX, flow_mux_core_stable_path;
    "flow_mux_fixed.x" => FLOW_MUX_FIXED_DSLX, flow_mux_fixed_path;
    "flow_mux_fixed_block.bx" => FLOW_MUX_FIXED_BLOCK_BX, flow_mux_fixed_block_path;
    "flow_mux_fixed_stable.x" => FLOW_MUX_FIXED_STABLE_DSLX, flow_mux_fixed_stable_path;
    "flow_mux_fixed_stable_block.bx" =>
        FLOW_MUX_FIXED_STABLE_BLOCK_BX, flow_mux_fixed_stable_block_path;
    "flow_mux_lru.x" => FLOW_MUX_LRU_DSLX, flow_mux_lru_path;
    "flow_mux_lru_block.bx" => FLOW_MUX_LRU_BLOCK_BX, flow_mux_lru_block_path;
    "flow_mux_lru_stable.x" => FLOW_MUX_LRU_STABLE_DSLX, flow_mux_lru_stable_path;
    "flow_mux_lru_stable_block.bx" => FLOW_MUX_LRU_STABLE_BLOCK_BX, flow_mux_lru_stable_block_path;
    "flow_mux_rr.x" => FLOW_MUX_RR_DSLX, flow_mux_rr_path;
    "flow_mux_rr_block.bx" => FLOW_MUX_RR_BLOCK_BX, flow_mux_rr_block_path;
    "flow_mux_rr_stable.x" => FLOW_MUX_RR_STABLE_DSLX, flow_mux_rr_stable_path;
    "flow_mux_rr_stable_block.bx" => FLOW_MUX_RR_STABLE_BLOCK_BX, flow_mux_rr_stable_block_path;
    "flow_mux_select.x" => FLOW_MUX_SELECT_DSLX, flow_mux_select_path;
    "flow_mux_select_block.bx" => FLOW_MUX_SELECT_BLOCK_BX, flow_mux_select_block_path;
    "flow_mux_select_unstable.x" => FLOW_MUX_SELECT_UNSTABLE_DSLX, flow_mux_select_unstable_path;
    "flow_mux_select_unstable_block.bx" =>
        FLOW_MUX_SELECT_UNSTABLE_BLOCK_BX, flow_mux_select_unstable_block_path;
    "flow_mux_weighted.x" => FLOW_MUX_WEIGHTED_DSLX, flow_mux_weighted_path;
    "flow_mux_weighted_lru.x" => FLOW_MUX_WEIGHTED_LRU_DSLX, flow_mux_weighted_lru_path;
    "flow_mux_weighted_lru_block.bx" =>
        FLOW_MUX_WEIGHTED_LRU_BLOCK_BX, flow_mux_weighted_lru_block_path;
    "flow_mux_weighted_rr.x" => FLOW_MUX_WEIGHTED_RR_DSLX, flow_mux_weighted_rr_path;
    "flow_mux_weighted_rr_block.bx" =>
        FLOW_MUX_WEIGHTED_RR_BLOCK_BX, flow_mux_weighted_rr_block_path;
    "flow_reg.bx" => FLOW_REG_BX, flow_reg_path;
    "flow_reg_both.x" => FLOW_REG_BOTH_DSLX, flow_reg_both_path;
    "flow_reg_both_block.bx" => FLOW_REG_BOTH_BLOCK_BX, flow_reg_both_block_path;
    "flow_reg_fwd.x" => FLOW_REG_FWD_DSLX, flow_reg_fwd_path;
    "flow_reg_fwd_block.bx" => FLOW_REG_FWD_BLOCK_BX, flow_reg_fwd_block_path;
    "flow_reg_none.x" => FLOW_REG_NONE_DSLX, flow_reg_none_path;
    "flow_reg_none_block.bx" => FLOW_REG_NONE_BLOCK_BX, flow_reg_none_block_path;
    "flow_reg_rev.x" => FLOW_REG_REV_DSLX, flow_reg_rev_path;
    "flow_reg_rev_block.bx" => FLOW_REG_REV_BLOCK_BX, flow_reg_rev_block_path;
    "flow_serializer.x" => FLOW_SERIALIZER_DSLX, flow_serializer_path;
    "flow_serializer_block.bx" => FLOW_SERIALIZER_BLOCK_BX, flow_serializer_block_path;
    "flow_valve.x" => FLOW_VALVE_DSLX, flow_valve_path;
    "flow_xbar_core.x" => FLOW_XBAR_CORE_DSLX, flow_xbar_core_path;
    "flow_xbar_fixed.x" => FLOW_XBAR_FIXED_DSLX, flow_xbar_fixed_path;
    "flow_xbar_fixed_block.bx" => FLOW_XBAR_FIXED_BLOCK_BX, flow_xbar_fixed_block_path;
    "flow_xbar_lru.x" => FLOW_XBAR_LRU_DSLX, flow_xbar_lru_path;
    "flow_xbar_lru_block.bx" => FLOW_XBAR_LRU_BLOCK_BX, flow_xbar_lru_block_path;
    "flow_xbar_rr.x" => FLOW_XBAR_RR_DSLX, flow_xbar_rr_path;
    "flow_xbar_rr_block.bx" => FLOW_XBAR_RR_BLOCK_BX, flow_xbar_rr_block_path;
    "mul_seq_variants.x" => MUL_SEQ_VARIANTS_DSLX, mul_seq_variants_path;
    "mul_variants.x" => MUL_VARIANTS_DSLX, mul_variants_path;
    "multi_xfer_distributor_rr.x" =>
        MULTI_XFER_DISTRIBUTOR_RR_DSLX, multi_xfer_distributor_rr_path;
    "multi_xfer_distributor_rr_block.bx" =>
        MULTI_XFER_DISTRIBUTOR_RR_BLOCK_BX, multi_xfer_distributor_rr_block_path;
    "multi_xfer_reg_fwd.x" => MULTI_XFER_REG_FWD_DSLX, multi_xfer_reg_fwd_path;
    "multi_xfer_reg_fwd_block.bx" => MULTI_XFER_REG_FWD_BLOCK_BX, multi_xfer_reg_fwd_block_path;
    "mux_bin.x" => MUX_BIN_DSLX, mux_bin_path;
    "mux_bin_array.x" => MUX_BIN_ARRAY_DSLX, mux_bin_array_path;
    "mux_onehot.x" => MUX_ONEHOT_DSLX, mux_onehot_path;
    "onehot2bin.x" => ONEHOT2BIN_DSLX, onehot2bin_path;
    "pipeline_check.bx" => PIPELINE_CHECK_BX, pipeline_check_path;
    "priority_encoder.x" => PRIORITY_ENCODER_DSLX, priority_encoder_path;
    "ram_addr_decoder.x" => RAM_ADDR_DECODER_DSLX, ram_addr_decoder_path;
    "ram_addr_decoder_block.bx" => RAM_ADDR_DECODER_BLOCK_BX, ram_addr_decoder_block_path;
    "ram_data_rd_pipe.x" => RAM_DATA_RD_PIPE_DSLX, ram_data_rd_pipe_path;
    "ram_data_rd_pipe_block.bx" => RAM_DATA_RD_PIPE_BLOCK_BX, ram_data_rd_pipe_block_path;
    "ram_flops.x" => RAM_FLOPS_DSLX, ram_flops_path;
    "ram_flops_block.bx" => RAM_FLOPS_BLOCK_BX, ram_flops_block_path;
    "ram_flops_tile.x" => RAM_FLOPS_TILE_DSLX, ram_flops_tile_path;
    "ram_flops_tile_block.bx" => RAM_FLOPS_TILE_BLOCK_BX, ram_flops_tile_block_path;
    "ram_initializer.x" => RAM_INITIALIZER_DSLX, ram_initializer_path;
    "ram_initializer_block.bx" => RAM_INITIALIZER_BLOCK_BX, ram_initializer_block_path;
    "shift_left.x" => SHIFT_LEFT_DSLX, shift_left_path;
    "shift_right.x" => SHIFT_RIGHT_DSLX, shift_right_path;
    "shift_rotate.x" => SHIFT_ROTATE_DSLX, shift_rotate_path;
    "tracker_freelist.x" => TRACKER_FREELIST_DSLX, tracker_freelist_path;
    "tracker_freelist_block.bx" => TRACKER_FREELIST_BLOCK_BX, tracker_freelist_block_path;
    "tracker_linked_list_ctrl.x" => TRACKER_LINKED_LIST_CTRL_DSLX, tracker_linked_list_ctrl_path;
    "tracker_linked_list_ctrl_block.bx" =>
        TRACKER_LINKED_LIST_CTRL_BLOCK_BX, tracker_linked_list_ctrl_block_path;
    "tracker_reorder.x" => TRACKER_REORDER_DSLX, tracker_reorder_path;
    "tracker_reorder_block.bx" => TRACKER_REORDER_BLOCK_BX, tracker_reorder_block_path;
    "tracker_reorder_buffer_ctrl_1r1w.x" =>
        TRACKER_REORDER_BUFFER_CTRL_1R1W_DSLX, tracker_reorder_buffer_ctrl_1r1w_path;
    "tracker_reorder_buffer_ctrl_1r1w_block.bx" =>
        TRACKER_REORDER_BUFFER_CTRL_1R1W_BLOCK_BX, tracker_reorder_buffer_ctrl_1r1w_block_path;
    "tracker_reorder_buffer_flops.x" =>
        TRACKER_REORDER_BUFFER_FLOPS_DSLX, tracker_reorder_buffer_flops_path;
    "tracker_reorder_buffer_flops_block.bx" =>
        TRACKER_REORDER_BUFFER_FLOPS_BLOCK_BX, tracker_reorder_buffer_flops_block_path;
    "tracker_sequence.x" => TRACKER_SEQUENCE_DSLX, tracker_sequence_path;
    "tracker_sequence_block.bx" => TRACKER_SEQUENCE_BLOCK_BX, tracker_sequence_block_path;
}
