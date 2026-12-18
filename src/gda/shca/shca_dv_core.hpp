// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <stdint.h>
#include <infiniband/verbs.h>

// Minimal Direct Verbs declarations for the general driver. Layouts match
// libshca 1.0.54.0 (shca-tools-ofed 3.500.4.B020). Keep this path independent
// of any large-system SDK headers installed in the environment.
enum {
  SHCA_DV_OBJ_QP = 1,
  SHCA_DV_OBJ_CQ = 2,
  SHCA_CQE_SIG_ERR = 12,
  SHCA_CQE_REQ_ERR = 13,
  SHCA_CQE_RESP_ERR = 14,
  SHCA_CQE_INVALID = 15,
  SHCA_WQE_CTRL_CQ_ALWAYS = 8,
  SHCA_WQE_SEND_INLINE = 1
};

// Only the CQ fields consumed by the GDA send-completion path are named.
struct shca_cqe64 {
  uint32_t reserved[13];
  uint8_t syndrome;
  uint8_t reserved4[3];
  uint32_t sop_qpn;
  uint8_t own_se_op;
  uint8_t reserved5;
  uint16_t wqe_counter;
};

struct shca_wqe_ctrl_seg {
  uint32_t opcode : 8;
  uint32_t wrid : 16;
  uint32_t bf_flag : 1;
  uint32_t reserved : 7;
  uint32_t ds : 6;
  uint32_t reserved0 : 2;
  uint32_t qpn : 24;
  uint8_t fm_ce_se;
  uint8_t rsvd[2];
  uint8_t signature;
  uint32_t imm;
};

struct shca_wqe_raddr_seg {
  uint64_t raddr;
  uint32_t rkey;
  uint32_t reserved;
};

struct shca_wqe_data_seg {
  uint32_t byte_count;
  uint32_t lkey;
  uint64_t addr;
};

struct shca_wqe_inline_data_seg {
  uint32_t length : 31;
  uint32_t is_inline : 1;
};

struct shca_wqe_atomic_seg {
  uint64_t swap_add;
  uint64_t compare;
};

struct shca_dv_wq {
  void* buf;
  uint32_t wqe_cnt;
  uint32_t stride;
};

struct shca_dv_fwb {
  void* reg;
  uint32_t size;
};

struct shca_dv_qp {
  int32_t* dbrec;
  shca_dv_wq sq;
  shca_dv_wq rq;
  shca_dv_fwb fwb;
  uint64_t comp_mask;
  uint64_t uar_mmap_offset;
};

struct shca_dv_cq {
  void* buf;
  int32_t* dbrec;
  uint32_t cqe_cnt;
  uint32_t cqe_size;
  void* cq_uar;
  uint32_t cqn;
  uint64_t comp_mask;
};

struct shca_dv_srq;
struct shca_dv_ah;

struct shca_dv_obj {
  struct { ibv_qp* in; shca_dv_qp* out; } qp;
  struct { ibv_cq* in; shca_dv_cq* out; } cq;
  struct { ibv_srq* in; shca_dv_srq* out; } srq;
  struct { ibv_ah* in; shca_dv_ah* out; } ah;
};
