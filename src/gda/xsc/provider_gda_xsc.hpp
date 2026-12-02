// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#ifndef LIBRARY_SRC_GDA_XSC_GDA_PROVIDER_HPP_
#define LIBRARY_SRC_GDA_XSC_GDA_PROVIDER_HPP_

/*
 * xscdv.h 由厂商 rdma-core-v44 提供（providers/xscale/xscdv.h），安装后位于
 * <infiniband/xscdv.h>。WQE/CQE/doorbell 布局与 xscdv_devx_* 接口均来自
 * MS200s适配手册。
 *
 * MS200s 关键约束：
 *   - 只支持 RC QP；不支持 RDMA atomic（FA/CAS），read outstanding = 1
 *   - 所有 QP 共享同一个 SQ doorbell / CQ doorbell MMIO 地址，doorbell 字内带 qp_id / cq_id
 *   - SQ WQE 固定 8 个 DS（128B），RQ WQE 4 个 DS（64B），QP depth 上限 1024
 */
extern "C" {
#include <infiniband/xscdv.h>
}

#include <cstdint>

/* DS (data segment) = 16B，WQE 下标与 DS 下标之间的换算 */
inline constexpr uint32_t XSC_GDA_DS_SHIFT     = 4;
inline constexpr uint32_t XSC_GDA_SQ_WQE_SHIFT = 7;  // 8 DS
inline constexpr uint32_t XSC_GDA_RQ_WQE_SHIFT = 6;  // 4 DS
inline constexpr uint32_t XSC_GDA_SQ_WQE_SIZE  = 1u << XSC_GDA_SQ_WQE_SHIFT;
inline constexpr uint32_t XSC_GDA_RQ_WQE_SIZE  = 1u << XSC_GDA_RQ_WQE_SHIFT;
inline constexpr uint32_t XSC_GDA_DS_PER_SQ_WQE = XSC_GDA_SQ_WQE_SIZE >> XSC_GDA_DS_SHIFT;
inline constexpr uint32_t XSC_GDA_WQE_TO_DS_SHIFT = XSC_GDA_SQ_WQE_SHIFT - XSC_GDA_DS_SHIFT;

/* CQE / doorbell 中的 wqe 位置是 16bit 的 DS 下标，对应 13bit 的 WQE 下标 */
inline constexpr uint32_t XSC_GDA_WQE_IDX_MASK = (1u << (16 - XSC_GDA_WQE_TO_DS_SHIFT)) - 1;

inline constexpr uint32_t XSC_GDA_MAX_QP_DEPTH = 1024;
/*
 * CQE 硬件布局（适配手册 struct xscdv_cqe，32B）：
 *   byte  0     : placeholder1，bit7 = 错误标志，整个字节为 syndrome
 *   byte  0..3  : placeholder1 / qp_id:15 / se / has_pph / type / with_immdt / csum_err
 *   byte  4..15 : imm_data / msg_len / vni
 *   byte 16..21 : ts:48
 *   byte 22..23 : wqe_id（WQE 起始 DS 下标）
 *   byte 24..27 : placeholder2 / rsv2 / rsv[0]
 *   byte 28..31 : rsv[1] / rsv1:15 / owner:1  -> owner 为该 dword 的 bit31
 * 偏移按硬件格式写死，不依赖头文件中 bitfield 结构体的编译器布局。
 *
 * 与厂商一致：CQ buffer 按每项 64B 分配（NVSHMEMI_IBGDA_CQE_SIZE），
 * 但 CQE 的实际步长是 32B（厂商 ibgda_get_cqe_ptr 用 sizeof(struct xscdv_cqe)）。
 */
inline constexpr uint32_t XSC_GDA_CQE_BUF_STRIDE = 64;
inline constexpr uint32_t XSC_GDA_CQE_SIZE = 32;
inline constexpr uint32_t XSC_GDA_CQE_OWNER_DW_OFFSET = 28;
inline constexpr uint32_t XSC_GDA_CQE_WQE_ID_OFFSET   = 22;
inline constexpr size_t   XSC_GDA_BUF_ALIGN = 1ul << 16;  // GPU page, 与厂商 IBGDA_GPAGE_SIZE 一致

/* inline 数据只放在一个 DS 里（ctrl + raddr + inline），与厂商 write_inline 一致 */
inline constexpr uint32_t XSC_GDA_MAX_INLINE_SIZE = 16;

/* CQE 第一个字节 bit7 置位表示错误，整个字节即 syndrome（0xc0~0xe8，见适配手册 3.1.5） */
inline constexpr uint8_t XSC_GDA_CQE_ERR_MASK = 0x80;

#if defined(XSCDV_SND_WQE_SHIFT)
static_assert(XSCDV_SND_WQE_SHIFT == XSC_GDA_SQ_WQE_SHIFT, "xscdv SQ WQE size mismatch");
#endif
#if defined(XSCDV_RCV_WQE_SHIFT)
static_assert(XSCDV_RCV_WQE_SHIFT == XSC_GDA_RQ_WQE_SHIFT, "xscdv RQ WQE size mismatch");
#endif
static_assert(sizeof(struct xscdv_wqe_ctrl_seg) == 16, "xscdv_wqe_ctrl_seg must be one DS");
static_assert(sizeof(struct xscdv_wqe_data_seg) == 16, "xscdv_wqe_data_seg must be one DS");
static_assert(sizeof(struct xscdv_cqe) == XSC_GDA_CQE_SIZE, "xscdv_cqe must be 32B (hardware CQE size)");

struct xscdv_funcs_t {
  decltype(&xscdv_devx_create_cq)     devx_create_cq;
  decltype(&xscdv_devx_destroy_cq)    devx_destroy_cq;
  decltype(&xscdv_devx_create_qp)     devx_create_qp;
  decltype(&xscdv_devx_destroy_qp)    devx_destroy_qp;
  decltype(&xscdv_devx_modify_qp)     devx_modify_qp;
  decltype(&xscdv_devx_alloc_uar)     devx_alloc_uar;
  decltype(&xscdv_devx_free_uar)      devx_free_uar;
  decltype(&xscdv_devx_get_device_id) devx_get_device_id;
  decltype(&xscdv_init_obj)           init_obj;
};

/* 每个 QP 在 host 侧保存的资源（CQ/WQ 都放在 GPU 显存里，通过 umem 注册给网卡） */
struct xsc_host_cq {
  struct ibv_cq *cq{nullptr};
  void *buf{nullptr};
  size_t size{0};
  uint32_t ncqe{0};
  uint32_t cqn{0};
};

struct xsc_host_qp {
  void *buf{nullptr};       // [RQ: depth * 64B][SQ: depth * 128B]
  size_t size{0};
  uint32_t depth{0};
  size_t sq_offset{0};
  uint32_t device_id{0};
};

#endif  // LIBRARY_SRC_GDA_XSC_GDA_PROVIDER_HPP_
