// SPDX-License-Identifier: Apache-2.0

//! Exposes DSLX and BX library sources as embedded text and import paths.

use std::path::Path;

pub const ARB_FIXED_DSLX: &str = include_str!("dslx/arb_fixed.x");
pub const ARB_GRANT_HOLD_DSLX: &str = include_str!("dslx/arb_grant_hold.x");
pub const ARB_GRANT_HOLD_BLOCK_BX: &str = include_str!("dslx/arb_grant_hold_block.bx");
pub const ARB_RR_DSLX: &str = include_str!("dslx/arb_rr.x");
pub const ARB_RR_BLOCK_BX: &str = include_str!("dslx/arb_rr_block.bx");
pub const ARB_PRI_RR_DSLX: &str = include_str!("dslx/arb_pri_rr.x");
pub const ARB_PRI_RR_BLOCK_BX: &str = include_str!("dslx/arb_pri_rr_block.bx");
pub const ARB_LRU_DSLX: &str = include_str!("dslx/arb_lru.x");
pub const ARB_LRU_BLOCK_BX: &str = include_str!("dslx/arb_lru_block.bx");
pub const ARB_MULTI_RR_DSLX: &str = include_str!("dslx/arb_multi_rr.x");
pub const ARB_MULTI_RR_BLOCK_BX: &str = include_str!("dslx/arb_multi_rr_block.bx");
pub const ARB_WEIGHT_DSLX: &str = include_str!("dslx/arb_weight.x");
pub const ARB_WEIGHTED_LRU_DSLX: &str = include_str!("dslx/arb_weighted_lru.x");
pub const ARB_WEIGHTED_LRU_BLOCK_BX: &str = include_str!("dslx/arb_weighted_lru_block.bx");
pub const ARB_WEIGHTED_RR_DSLX: &str = include_str!("dslx/arb_weighted_rr.x");
pub const ARB_WEIGHTED_RR_BLOCK_BX: &str = include_str!("dslx/arb_weighted_rr_block.bx");
pub const SHIFT_LEFT_DSLX: &str = include_str!("dslx/shift_left.x");
pub const SHIFT_RIGHT_DSLX: &str = include_str!("dslx/shift_right.x");
pub const BIT_SCANS_DSLX: &str = include_str!("dslx/bit_scans.x");
pub const PRIORITY_ENCODER_DSLX: &str = include_str!("dslx/priority_encoder.x");
pub const DEMUX_BIN_DSLX: &str = include_str!("dslx/demux_bin.x");
pub const MUX_BIN_DSLX: &str = include_str!("dslx/mux_bin.x");
pub const MUX_BIN_ARRAY_DSLX: &str = include_str!("dslx/mux_bin_array.x");
pub const MUX_ONEHOT_DSLX: &str = include_str!("dslx/mux_onehot.x");
pub const DEMUX_ONEHOT_DSLX: &str = include_str!("dslx/demux_onehot.x");
pub const BIN2ONEHOT_DSLX: &str = include_str!("dslx/bin2onehot.x");
pub const ONEHOT2BIN_DSLX: &str = include_str!("dslx/onehot2bin.x");
pub const COUNTONES_DSLX: &str = include_str!("dslx/countones.x");
pub const FIFO_FLOPS_DSLX: &str = include_str!("dslx/fifo_flops.x");
pub const FIFO_FLOPS_BLOCK_BX: &str = include_str!("dslx/fifo_flops_block.bx");
pub const FIFO_FLOPS_PUSH_CREDIT_DSLX: &str = include_str!("dslx/fifo_flops_push_credit.x");
pub const FIFO_FLOPS_PUSH_CREDIT_BLOCK_BX: &str =
    include_str!("dslx/fifo_flops_push_credit_block.bx");
pub const FIFO_STAGING_BUFFER_DSLX: &str = include_str!("dslx/fifo_staging_buffer.x");
pub const FIFO_STAGING_BUFFER_BLOCK_BX: &str = include_str!("dslx/fifo_staging_buffer_block.bx");
pub const FIFO_CTRL_1R1W_DSLX: &str = include_str!("dslx/fifo_ctrl_1r1w.x");
pub const FIFO_CTRL_1R1W_BLOCK_BX: &str = include_str!("dslx/fifo_ctrl_1r1w_block.bx");
pub const FIFO_CTRL_1R1W_PUSH_CREDIT_DSLX: &str = include_str!("dslx/fifo_ctrl_1r1w_push_credit.x");
pub const FIFO_CTRL_1R1W_PUSH_CREDIT_BLOCK_BX: &str =
    include_str!("dslx/fifo_ctrl_1r1w_push_credit_block.bx");
pub const RAM_ADDR_DECODER_DSLX: &str = include_str!("dslx/ram_addr_decoder.x");
pub const RAM_ADDR_DECODER_BLOCK_BX: &str = include_str!("dslx/ram_addr_decoder_block.bx");
pub const RAM_DATA_RD_PIPE_DSLX: &str = include_str!("dslx/ram_data_rd_pipe.x");
pub const RAM_DATA_RD_PIPE_BLOCK_BX: &str = include_str!("dslx/ram_data_rd_pipe_block.bx");
pub const RAM_FLOPS_DSLX: &str = include_str!("dslx/ram_flops.x");
pub const RAM_FLOPS_BLOCK_BX: &str = include_str!("dslx/ram_flops_block.bx");
pub const RAM_FLOPS_TILE_DSLX: &str = include_str!("dslx/ram_flops_tile.x");
pub const RAM_FLOPS_TILE_BLOCK_BX: &str = include_str!("dslx/ram_flops_tile_block.bx");
pub const RAM_INITIALIZER_DSLX: &str = include_str!("dslx/ram_initializer.x");
pub const RAM_INITIALIZER_BLOCK_BX: &str = include_str!("dslx/ram_initializer_block.bx");
pub const FLOW_FORK_DSLX: &str = include_str!("dslx/flow_fork.x");
pub const FLOW_FORK_SELECT_MULTIHOT_DSLX: &str = include_str!("dslx/flow_fork_select_multihot.x");
pub const FLOW_MUX_LRU_DSLX: &str = include_str!("dslx/flow_mux_lru.x");
pub const FLOW_MUX_LRU_BLOCK_BX: &str = include_str!("dslx/flow_mux_lru_block.bx");
pub const FLOW_MUX_LRU_STABLE_DSLX: &str = include_str!("dslx/flow_mux_lru_stable.x");
pub const FLOW_MUX_LRU_STABLE_BLOCK_BX: &str = include_str!("dslx/flow_mux_lru_stable_block.bx");
pub const FLOW_MUX_WEIGHTED_DSLX: &str = include_str!("dslx/flow_mux_weighted.x");
pub const FLOW_MUX_WEIGHTED_LRU_DSLX: &str = include_str!("dslx/flow_mux_weighted_lru.x");
pub const FLOW_MUX_WEIGHTED_LRU_BLOCK_BX: &str =
    include_str!("dslx/flow_mux_weighted_lru_block.bx");
pub const FLOW_MUX_WEIGHTED_RR_DSLX: &str = include_str!("dslx/flow_mux_weighted_rr.x");
pub const FLOW_MUX_WEIGHTED_RR_BLOCK_BX: &str = include_str!("dslx/flow_mux_weighted_rr_block.bx");
pub const FLOW_JOIN_DSLX: &str = include_str!("dslx/flow_join.x");
pub const FLOW_JOIN_SELECT_MULTIHOT_DSLX: &str = include_str!("dslx/flow_join_select_multihot.x");
pub const FLOW_REG_FWD_DSLX: &str = include_str!("dslx/flow_reg_fwd.x");
pub const FLOW_REG_FWD_BLOCK_BX: &str = include_str!("dslx/flow_reg_fwd_block.bx");
pub const MULTI_XFER_REG_FWD_DSLX: &str = include_str!("dslx/multi_xfer_reg_fwd.x");
pub const MULTI_XFER_REG_FWD_BLOCK_BX: &str = include_str!("dslx/multi_xfer_reg_fwd_block.bx");
pub const TRACKER_SEQUENCE_DSLX: &str = include_str!("dslx/tracker_sequence.x");
pub const TRACKER_SEQUENCE_BLOCK_BX: &str = include_str!("dslx/tracker_sequence_block.bx");
pub const TRACKER_REORDER_DSLX: &str = include_str!("dslx/tracker_reorder.x");
pub const TRACKER_REORDER_BLOCK_BX: &str = include_str!("dslx/tracker_reorder_block.bx");
pub const TRACKER_REORDER_BUFFER_CTRL_1R1W_DSLX: &str =
    include_str!("dslx/tracker_reorder_buffer_ctrl_1r1w.x");
pub const TRACKER_REORDER_BUFFER_CTRL_1R1W_BLOCK_BX: &str =
    include_str!("dslx/tracker_reorder_buffer_ctrl_1r1w_block.bx");
pub const TRACKER_REORDER_BUFFER_FLOPS_DSLX: &str =
    include_str!("dslx/tracker_reorder_buffer_flops.x");
pub const TRACKER_REORDER_BUFFER_FLOPS_BLOCK_BX: &str =
    include_str!("dslx/tracker_reorder_buffer_flops_block.bx");
pub const TRACKER_FREELIST_DSLX: &str = include_str!("dslx/tracker_freelist.x");
pub const TRACKER_FREELIST_BLOCK_BX: &str = include_str!("dslx/tracker_freelist_block.bx");
pub const TRACKER_LINKED_LIST_CTRL_DSLX: &str = include_str!("dslx/tracker_linked_list_ctrl.x");
pub const TRACKER_LINKED_LIST_CTRL_BLOCK_BX: &str =
    include_str!("dslx/tracker_linked_list_ctrl_block.bx");
pub const FLOW_REG_REV_DSLX: &str = include_str!("dslx/flow_reg_rev.x");
pub const FLOW_REG_REV_BLOCK_BX: &str = include_str!("dslx/flow_reg_rev_block.bx");
pub const FLOW_REG_BOTH_DSLX: &str = include_str!("dslx/flow_reg_both.x");
pub const FLOW_REG_BOTH_BLOCK_BX: &str = include_str!("dslx/flow_reg_both_block.bx");
pub const FLOW_REG_NONE_DSLX: &str = include_str!("dslx/flow_reg_none.x");
pub const FLOW_REG_NONE_BLOCK_BX: &str = include_str!("dslx/flow_reg_none_block.bx");
pub const FLOW_BUFFER_BLOCK_BX: &str = include_str!("dslx/flow_buffer_block.bx");
pub const FLOW_VALVE_DSLX: &str = include_str!("dslx/flow_valve.x");
pub const CLZ_VARIANTS_DSLX: &str = include_str!("dslx/clz_variants.x");
pub const ADD_VARIANTS_DSLX: &str = include_str!("dslx/add_variants.x");
pub const MUL_VARIANTS_DSLX: &str = include_str!("dslx/mul_variants.x");
pub const ADD_SEQ_VARIANTS_DSLX: &str = include_str!("dslx/add_seq_variants.x");
pub const MUL_SEQ_VARIANTS_DSLX: &str = include_str!("dslx/mul_seq_variants.x");
pub const DELAY_DSLX: &str = include_str!("dslx/delay.x");
pub const DELAY_BLOCK_BX: &str = include_str!("dslx/delay_block.bx");
pub const DELAY_VALID_DSLX: &str = include_str!("dslx/delay_valid.x");
pub const DELAY_VALID_BLOCK_BX: &str = include_str!("dslx/delay_valid_block.bx");
pub const DELAY_VALID_NR_BLOCK_BX: &str = include_str!("dslx/delay_valid_nr_block.bx");
pub const PIPELINE_CHECK_BX: &str = include_str!("dslx/pipeline_check.bx");
pub const ECC_SED_DECODER_DSLX: &str = include_str!("dslx/ecc_sed_decoder.x");
pub const ECC_SED_DECODER_BLOCK_BX: &str = include_str!("dslx/ecc_sed_decoder_block.bx");
pub const ECC_SED_ENCODER_DSLX: &str = include_str!("dslx/ecc_sed_encoder.x");
pub const ECC_SED_ENCODER_BLOCK_BX: &str = include_str!("dslx/ecc_sed_encoder_block.bx");
pub const ECC_SECDED_ENCODER_DSLX: &str = include_str!("dslx/ecc_secded_encoder.x");
pub const ECC_SECDED_ENCODER_BLOCK_BX: &str = include_str!("dslx/ecc_secded_encoder_block.bx");
pub const ECC_SECDED_DECODER_DSLX: &str = include_str!("dslx/ecc_secded_decoder.x");
pub const ECC_SECDED_DECODER_BLOCK_BX: &str = include_str!("dslx/ecc_secded_decoder_block.bx");
pub const ECC_SECDED_PARITY_DSLX: &str = include_str!("dslx/ecc_secded_parity.x");
pub const COUNTER_DSLX: &str = include_str!("dslx/counter.x");
pub const COUNTER_BLOCK_BX: &str = include_str!("dslx/counter_block.bx");
pub const COUNTER_DECR_DSLX: &str = include_str!("dslx/counter_decr.x");
pub const COUNTER_DECR_BLOCK_BX: &str = include_str!("dslx/counter_decr_block.bx");
pub const COUNTER_INCR_DSLX: &str = include_str!("dslx/counter_incr.x");
pub const COUNTER_INCR_BLOCK_BX: &str = include_str!("dslx/counter_incr_block.bx");
pub const CREDIT_COUNTER_DSLX: &str = include_str!("dslx/credit_counter.x");
pub const CREDIT_COUNTER_BLOCK_BX: &str = include_str!("dslx/credit_counter_block.bx");
pub const CREDIT_RECEIVER_DSLX: &str = include_str!("dslx/credit_receiver.x");
pub const CREDIT_RECEIVER_BLOCK_BX: &str = include_str!("dslx/credit_receiver_block.bx");
pub const CREDIT_SENDER_DSLX: &str = include_str!("dslx/credit_sender.x");
pub const CREDIT_SENDER_BLOCK_BX: &str = include_str!("dslx/credit_sender_block.bx");

pub const DSLX_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx");

pub fn dslx_dir() -> &'static Path {
    Path::new(DSLX_DIR)
}

pub fn arb_fixed_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/arb_fixed.x"))
}

pub fn arb_grant_hold_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_grant_hold.x"
    ))
}

pub fn arb_grant_hold_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_grant_hold_block.bx"
    ))
}

pub fn arb_rr_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/arb_rr.x"))
}

pub fn arb_rr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_rr_block.bx"
    ))
}

pub fn arb_pri_rr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_pri_rr.x"
    ))
}

pub fn arb_pri_rr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_pri_rr_block.bx"
    ))
}

pub fn arb_lru_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/arb_lru.x"))
}

pub fn arb_lru_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_lru_block.bx"
    ))
}

pub fn arb_multi_rr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_multi_rr.x"
    ))
}

pub fn arb_multi_rr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_multi_rr_block.bx"
    ))
}

pub fn arb_weight_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_weight.x"
    ))
}

pub fn arb_weighted_lru_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_weighted_lru.x"
    ))
}

pub fn arb_weighted_lru_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_weighted_lru_block.bx"
    ))
}

pub fn arb_weighted_rr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_weighted_rr.x"
    ))
}

pub fn arb_weighted_rr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/arb_weighted_rr_block.bx"
    ))
}

pub fn shift_left_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/shift_left.x"
    ))
}

pub fn shift_right_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/shift_right.x"
    ))
}

pub fn bit_scans_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/bit_scans.x"))
}

pub fn priority_encoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/priority_encoder.x"
    ))
}

pub fn demux_bin_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/demux_bin.x"))
}

pub fn mux_bin_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/mux_bin.x"))
}

pub fn mux_bin_array_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/mux_bin_array.x"
    ))
}

pub fn mux_onehot_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/mux_onehot.x"
    ))
}

pub fn demux_onehot_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/demux_onehot.x"
    ))
}

pub fn bin2onehot_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/bin2onehot.x"
    ))
}

pub fn onehot2bin_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/onehot2bin.x"
    ))
}

pub fn countones_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/countones.x"))
}

pub fn fifo_flops_push_credit_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_flops_push_credit.x"
    ))
}

pub fn fifo_flops_push_credit_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_flops_push_credit_block.bx"
    ))
}

pub fn fifo_flops_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_flops.x"
    ))
}

pub fn fifo_flops_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_flops_block.bx"
    ))
}

pub fn fifo_staging_buffer_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_staging_buffer.x"
    ))
}

pub fn fifo_staging_buffer_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_staging_buffer_block.bx"
    ))
}

pub fn fifo_ctrl_1r1w_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_ctrl_1r1w.x"
    ))
}

pub fn fifo_ctrl_1r1w_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_ctrl_1r1w_block.bx"
    ))
}

pub fn fifo_ctrl_1r1w_push_credit_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_ctrl_1r1w_push_credit.x"
    ))
}

pub fn fifo_ctrl_1r1w_push_credit_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/fifo_ctrl_1r1w_push_credit_block.bx"
    ))
}

pub fn ram_addr_decoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_addr_decoder.x"
    ))
}

pub fn ram_addr_decoder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_addr_decoder_block.bx"
    ))
}

pub fn ram_data_rd_pipe_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_data_rd_pipe.x"
    ))
}

pub fn ram_data_rd_pipe_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_data_rd_pipe_block.bx"
    ))
}

pub fn ram_flops_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/ram_flops.x"))
}

pub fn ram_flops_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_flops_block.bx"
    ))
}

pub fn ram_flops_tile_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_flops_tile.x"
    ))
}

pub fn ram_flops_tile_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_flops_tile_block.bx"
    ))
}

pub fn ram_initializer_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_initializer.x"
    ))
}

pub fn ram_initializer_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ram_initializer_block.bx"
    ))
}

pub fn flow_fork_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/flow_fork.x"))
}

pub fn flow_fork_select_multihot_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_fork_select_multihot.x"
    ))
}

pub fn flow_mux_lru_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_lru.x"
    ))
}

pub fn flow_mux_lru_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_lru_block.bx"
    ))
}

pub fn flow_mux_lru_stable_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_lru_stable.x"
    ))
}

pub fn flow_mux_lru_stable_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_lru_stable_block.bx"
    ))
}

pub fn flow_mux_weighted_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_weighted.x"
    ))
}

pub fn flow_mux_weighted_lru_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_weighted_lru.x"
    ))
}

pub fn flow_mux_weighted_lru_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_weighted_lru_block.bx"
    ))
}

pub fn flow_mux_weighted_rr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_weighted_rr.x"
    ))
}

pub fn flow_mux_weighted_rr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_mux_weighted_rr_block.bx"
    ))
}

pub fn flow_join_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/flow_join.x"))
}

pub fn flow_join_select_multihot_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_join_select_multihot.x"
    ))
}

pub fn flow_reg_fwd_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_fwd.x"
    ))
}

pub fn flow_reg_fwd_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_fwd_block.bx"
    ))
}

pub fn multi_xfer_reg_fwd_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/multi_xfer_reg_fwd.x"
    ))
}

pub fn multi_xfer_reg_fwd_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/multi_xfer_reg_fwd_block.bx"
    ))
}

pub fn tracker_sequence_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_sequence.x"
    ))
}

pub fn tracker_sequence_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_sequence_block.bx"
    ))
}

pub fn tracker_reorder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder.x"
    ))
}

pub fn tracker_reorder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder_block.bx"
    ))
}

pub fn tracker_reorder_buffer_ctrl_1r1w_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder_buffer_ctrl_1r1w.x"
    ))
}

pub fn tracker_reorder_buffer_ctrl_1r1w_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder_buffer_ctrl_1r1w_block.bx"
    ))
}

pub fn tracker_reorder_buffer_flops_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder_buffer_flops.x"
    ))
}

pub fn tracker_reorder_buffer_flops_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_reorder_buffer_flops_block.bx"
    ))
}

pub fn tracker_linked_list_ctrl_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_linked_list_ctrl.x"
    ))
}

pub fn tracker_linked_list_ctrl_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_linked_list_ctrl_block.bx"
    ))
}

pub fn tracker_freelist_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_freelist.x"
    ))
}

pub fn tracker_freelist_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/tracker_freelist_block.bx"
    ))
}

pub fn flow_reg_rev_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_rev.x"
    ))
}

pub fn flow_reg_rev_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_rev_block.bx"
    ))
}

pub fn flow_reg_both_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_both.x"
    ))
}

pub fn flow_reg_both_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_both_block.bx"
    ))
}

pub fn flow_reg_none_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_none.x"
    ))
}

pub fn flow_reg_none_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_reg_none_block.bx"
    ))
}

pub fn flow_buffer_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_buffer_block.bx"
    ))
}

pub fn flow_valve_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/flow_valve.x"
    ))
}

pub fn clz_variants_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/clz_variants.x"
    ))
}

pub fn add_variants_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/add_variants.x"
    ))
}

pub fn mul_variants_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/mul_variants.x"
    ))
}

pub fn add_seq_variants_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/add_seq_variants.x"
    ))
}

pub fn mul_seq_variants_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/mul_seq_variants.x"
    ))
}

pub fn delay_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/delay.x"))
}

pub fn delay_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/delay_block.bx"
    ))
}

pub fn delay_valid_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/delay_valid.x"
    ))
}

pub fn delay_valid_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/delay_valid_block.bx"
    ))
}

pub fn delay_valid_nr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/delay_valid_nr_block.bx"
    ))
}

/// Returns the BX module for checking fixed-latency pipeline results.
pub fn pipeline_check_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/pipeline_check.bx"
    ))
}

pub fn ecc_sed_decoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_sed_decoder.x"
    ))
}

pub fn ecc_sed_decoder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_sed_decoder_block.bx"
    ))
}

pub fn ecc_sed_encoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_sed_encoder.x"
    ))
}

pub fn ecc_sed_encoder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_sed_encoder_block.bx"
    ))
}

pub fn ecc_secded_encoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_secded_encoder.x"
    ))
}

pub fn ecc_secded_encoder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_secded_encoder_block.bx"
    ))
}

pub fn ecc_secded_decoder_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_secded_decoder.x"
    ))
}

pub fn ecc_secded_decoder_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_secded_decoder_block.bx"
    ))
}

pub fn ecc_secded_parity_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/ecc_secded_parity.x"
    ))
}

pub fn counter_path() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/dslx/counter.x"))
}

pub fn counter_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/counter_block.bx"
    ))
}

pub fn counter_decr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/counter_decr.x"
    ))
}

pub fn counter_decr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/counter_decr_block.bx"
    ))
}

pub fn counter_incr_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/counter_incr.x"
    ))
}

pub fn counter_incr_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/counter_incr_block.bx"
    ))
}

pub fn credit_counter_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_counter.x"
    ))
}

pub fn credit_counter_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_counter_block.bx"
    ))
}

pub fn credit_receiver_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_receiver.x"
    ))
}

pub fn credit_receiver_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_receiver_block.bx"
    ))
}

pub fn credit_sender_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_sender.x"
    ))
}

pub fn credit_sender_block_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/dslx/credit_sender_block.bx"
    ))
}
