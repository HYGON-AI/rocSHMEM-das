// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

/*
 * 与 shca/mlx5 wave 路径保持相同的并发模型（sq_posted 预留 -> 构建 WQE -> 按序 ring doorbell ->
 * quiet 收割 CQE 推进 sq_sunk），差异点：
 *   - WQE：ctrl(16B) + remote seg(16B) + local seg / inline(16B)，固定占 8 个 DS(128B)；
 *     ctrl.wqe_id 与 doorbell.next_pid 均为 16bit 的 DS 下标 = (wqe 计数 << 3)；
 *   - SQ doorbell：所有 QP 共享一个 MMIO 寄存器，写 {next_pid, qp_id}；
 *   - CQE：通过最后一个 dword 的 bit31 owner 与 (cons >> log2(ncqe)) & 1 比较判断有效；
 *     首字节 bit7 为错误标志；消费后写共享 CQ doorbell {cq_next_cid, cq_id}；
 *   - 无 RDMA atomic：nonfetch AMO 一律改为 8B RDMA WRITE inline（写值），fetch / CAS 不支持。
 */

#include "gda/queue_pair.hpp"
#include "util.hpp"
#include "containers/free_list_impl.hpp"

namespace rocshmem {

/******************************************************************************
 ********************************** HELPERS ***********************************
 *****************************************************************************/
__device__ static __forceinline__ uint16_t xsc_wqe_ds_idx(uint64_t sq_counter) {
  return static_cast<uint16_t>(sq_counter << XSC_GDA_WQE_TO_DS_SHIFT);
}

/* 一个 DS = 16B，拆成两个 8B volatile store 写入 WQE（HIP 的 uint4 不支持 volatile 赋值） */
__device__ static __forceinline__ void xsc_store_ds(void *dst, const void *src) {
  uint64_t v[2];
  __builtin_memcpy(v, src, sizeof(v));
  volatile uint64_t *d = reinterpret_cast<volatile uint64_t*>(dst);
  d[0] = v[0];
  d[1] = v[1];
}

__device__ static __forceinline__ void xsc_clear_ds(void *dst) {
  volatile uint64_t *d = reinterpret_cast<volatile uint64_t*>(dst);
  d[0] = 0;
  d[1] = 0;
}

__device__ static __forceinline__ void* xsc_sq_wqe_ptr(uint64_t *sq_buf, uint64_t sq_index) {
  return reinterpret_cast<uint8_t*>(sq_buf) + sq_index * XSC_GDA_SQ_WQE_SIZE;
}

__device__ static __forceinline__ volatile uint8_t* xsc_cqe_ptr(uint8_t *cq_buf, uint64_t cq_index) {
  return cq_buf + cq_index * XSC_GDA_CQE_SIZE;
}

/* CQE 有效：owner == 当前轮次的 phase（CQ 初始化时 owner 全为 1，第一轮硬件写 0） */
__device__ static __forceinline__ bool xsc_cqe_is_valid(volatile uint8_t *cqe, uint64_t cq_consumer,
                                                       uint32_t cq_log_cnt) {
  uint32_t owner_dw = *reinterpret_cast<volatile uint32_t*>(cqe + XSC_GDA_CQE_OWNER_DW_OFFSET);
  uint32_t owner = (owner_dw >> 31) & 1;
  return owner == ((cq_consumer >> cq_log_cnt) & 1);
}

__device__ static __forceinline__ uint64_t xsc_cqe_wqe_idx(volatile uint8_t *cqe) {
  uint16_t ds_idx = *reinterpret_cast<volatile uint16_t*>(cqe + XSC_GDA_CQE_WQE_ID_OFFSET);
  return (ds_idx >> XSC_GDA_WQE_TO_DS_SHIFT) & XSC_GDA_WQE_IDX_MASK;
}

__device__ void QueuePair::xsc_check_cqe(volatile uint8_t *cqe, uint64_t cq_consumer) {
  uint8_t syndrome = cqe[0];
  if (__builtin_expect((syndrome & XSC_GDA_CQE_ERR_MASK) != 0, 0)) {
    const volatile uint32_t *dw = reinterpret_cast<const volatile uint32_t*>(cqe);
    printf("rocshmem::gda::xsc CQE error: syndrome=%#x qpn=%u cqn=%u cq_consumer=%lu "
           "cqe=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
           syndrome, qp_num, xsc_cqn, (unsigned long)cq_consumer,
           dw[0], dw[1], dw[2], dw[3], dw[4], dw[5], dw[6], dw[7]);
    abort();
  }
}

/*
 * SQ doorbell：{next_pid:16 = 下一个待处理 WQE 的 DS 下标, qp_id:15}，所有 QP 共享同一寄存器。
 * 写 doorbell 之前必须保证 WQE 已对网卡可见：WQE 放在 GPU uncached 显存中，网卡经 PCIe 读取，
 * 因此先 system fence，再刷 HDP（shca/mlx5 只在 RMA 路径刷，XSC 的 AMO/inline WQE 同样在显存里）。
 */
__device__ void QueuePair::xsc_ring_sq_db(uint64_t sq_counter) {
  union xscdv_andes_send_doorbell db;
  db.raw = 0;
  db.next_pid = xsc_wqe_ds_idx(sq_counter);
  db.qp_id = qp_num;

  __threadfence_system();
  if (gpuHdpReg != nullptr) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(gpuHdpReg), (uint32_t)0x1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  __hip_atomic_store(const_cast<uint32_t*>(xsc_sq_db), db.raw, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* CQ doorbell：{cq_next_cid:16 = 下一个待消费的 CQE 下标, cq_id:15, arm:1 = 0} */
__device__ void QueuePair::xsc_ring_cq_db(uint64_t cq_consumer) {
  union xscdv_andes_cq_doorbell db;
  db.val = 0;
  db.cq_next_cid = static_cast<uint16_t>(cq_consumer & 0xffff);
  db.cq_id = xsc_cqn;
  db.arm = 0;

  __hip_atomic_store(const_cast<uint32_t*>(xsc_cq_db), db.val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/*
 * RDMA WRITE / READ：ctrl + remote seg + local seg（ds_data_num = 2）；
 * 小于等于 inline_threshold 的 WRITE 走 inline（in_line = 1，数据放在第 3 个 DS）。
 */
__device__ __forceinline__ void QueuePair::xsc_build_rma_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t laddr,
    uintptr_t raddr, int32_t size, uint8_t opcode, bool signaled, int flag) {
  if (size <= static_cast<int32_t>(inline_threshold) && opcode == gda_op_rdma_write) {
    xsc_build_write_inline_wqe(my_sq_counter, my_sq_index, raddr,
                               reinterpret_cast<const void*>(laddr), size, signaled);
    return;
  }

  outstanding_wqes[my_sq_counter & XSC_GDA_WQE_IDX_MASK] = my_sq_counter;
  uint8_t *wqe = reinterpret_cast<uint8_t*>(xsc_sq_wqe_ptr(sq_buf, my_sq_index));

  struct xscdv_wqe_ctrl_seg ctrl;
  struct xscdv_wqe_data_seg rseg;
  struct xscdv_wqe_data_seg lseg;
  memset(&ctrl, 0, sizeof(ctrl));
  memset(&rseg, 0, sizeof(rseg));
  memset(&lseg, 0, sizeof(lseg));

  ctrl.msg_opcode  = opcode;
  ctrl.ds_data_num = 2;
  ctrl.wqe_id      = xsc_wqe_ds_idx(my_sq_counter);
  ctrl.msg_len     = static_cast<uint32_t>(size);
  ctrl.ce          = signaled ? 1 : 0;

  rseg.va      = raddr;
  rseg.mkey    = rkey;
  rseg.seg_len = static_cast<uint32_t>(size);

  lseg.va      = laddr;
  lseg.mkey    = (flag == 0) ? lkey_hdp : lkey;
  lseg.seg_len = static_cast<uint32_t>(size);

  xsc_store_ds(wqe + 0 * 16, &ctrl);
  xsc_store_ds(wqe + 1 * 16, &rseg);
  xsc_store_ds(wqe + 2 * 16, &lseg);
  /* 与厂商实现一致，清空 WQE 剩余 DS，避免残留旧数据（调通后可评估去掉） */
  for (uint32_t i = 3; i < XSC_GDA_DS_PER_SQ_WQE; i++) {
    xsc_clear_ds(wqe + i * 16);
  }
}

/* RDMA WRITE inline：ctrl + remote seg + inline data（<= 16B），用于小消息和 AMO 替代 */
__device__ __forceinline__ void QueuePair::xsc_build_write_inline_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t raddr,
    const void *data, uint32_t size, bool signaled) {
  outstanding_wqes[my_sq_counter & XSC_GDA_WQE_IDX_MASK] = my_sq_counter;
  uint8_t *wqe = reinterpret_cast<uint8_t*>(xsc_sq_wqe_ptr(sq_buf, my_sq_index));

  struct xscdv_wqe_ctrl_seg ctrl;
  struct xscdv_wqe_data_seg rseg;
  memset(&ctrl, 0, sizeof(ctrl));
  memset(&rseg, 0, sizeof(rseg));

  ctrl.msg_opcode  = gda_op_rdma_write;
  ctrl.ds_data_num = 2;  // remote seg + inline seg
  ctrl.wqe_id      = xsc_wqe_ds_idx(my_sq_counter);
  ctrl.msg_len     = size;
  ctrl.in_line     = 1;
  ctrl.ce          = signaled ? 1 : 0;

  rseg.va      = raddr;
  rseg.mkey    = rkey;
  rseg.seg_len = size;

  uint8_t inl[16] = {0};
  __builtin_memcpy(inl, data, size <= sizeof(inl) ? size : sizeof(inl));

  xsc_store_ds(wqe + 0 * 16, &ctrl);
  xsc_store_ds(wqe + 1 * 16, &rseg);
  xsc_store_ds(wqe + 2 * 16, inl);
  for (uint32_t i = 3; i < XSC_GDA_DS_PER_SQ_WQE; i++) {
    xsc_clear_ds(wqe + i * 16);
  }
}

/******************************************************************************
 ********************************* WAVE PATH **********************************
 *****************************************************************************/
__device__ void QueuePair::xsc_quiet() {
  constexpr size_t BROADCAST_SIZE = 1024 / WF_SIZE;
  __shared__ uint64_t wqe_broadcast[BROADCAST_SIZE];
  uint8_t wavefront_id = get_flat_block_id() / WF_SIZE;
  wqe_broadcast[wavefront_id] = 0;

  uint64_t activemask = get_active_lane_mask();
  uint8_t num_active_lanes = get_active_lane_count(activemask);
  uint8_t my_logical_lane_id = get_active_lane_num(activemask);
  bool is_leader{my_logical_lane_id == 0};
  const uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  while (true) {
    bool done{false};
    uint64_t quiet_amount{0};
    uint64_t wave_cq_consumer{0};
    while (!done) {
      uint64_t active = __hip_atomic_load(&quiet_active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      uint64_t posted = __hip_atomic_load(&quiet_posted, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      uint64_t completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (!(posted - completed)) {
        return;
      }
      int64_t quiet_val = posted - active;
      if (quiet_val <= 0) {
        continue;
      }
      quiet_amount = min(num_active_lanes, quiet_val);
      if (is_leader) {
        done = __hip_atomic_compare_exchange_strong(&quiet_active, &active, active + quiet_amount,
                                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (done) {
          wave_cq_consumer = __hip_atomic_fetch_add((uint64_t*)&cq_consumer, quiet_amount,
                                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
      done = __shfl(done, leader_phys_lane_id);
    }
    wave_cq_consumer = __shfl(wave_cq_consumer, leader_phys_lane_id);
    uint64_t my_cq_consumer = wave_cq_consumer + my_logical_lane_id;
    uint64_t my_cq_index = my_cq_consumer & (cq_cnt - 1);

    if (my_logical_lane_id < quiet_amount) {
      volatile uint8_t *cqe = xsc_cqe_ptr(xsc_cq_buf, my_cq_index);
      bool vote_failed{true};
      while (vote_failed) {
        bool my_vote = xsc_cqe_is_valid(cqe, my_cq_consumer, cq_log_cnt);
        uint64_t votes = __ballot(my_vote);
        vote_failed = __popcll(votes) < quiet_amount;
      }
      __atomic_signal_fence(__ATOMIC_SEQ_CST);

      xsc_check_cqe(cqe, my_cq_consumer);

      uint64_t wqe_id = outstanding_wqes[xsc_cqe_wqe_idx(cqe)];
      __hip_atomic_fetch_max(&wqe_broadcast[wavefront_id], wqe_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    if (is_leader) {
      uint64_t completed {0};
      do {
        completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      } while (completed != wave_cq_consumer);

      xsc_ring_cq_db(wave_cq_consumer + quiet_amount);

      uint64_t sunk_wqe_id = wqe_broadcast[wavefront_id];
      __hip_atomic_fetch_max(&sq_sunk, sunk_wqe_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_fetch_add((uint64_t*)&quiet_completed, quiet_amount, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

/*
 * 流控：outstanding WQE 不能超过 min(SQ 深度, CQ 深度)。
 * MS200s 不支持 CQ overrun，这里同时保证了 CQ 不会溢出。
 */
__device__ __forceinline__ void QueuePair::xsc_wait_for_free_sq_slots(
    uint64_t wave_sq_counter, uint8_t num_active_lanes) {
  while (true) {
    uint64_t db_touched = __hip_atomic_load(&sq_db_touched, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    uint64_t sunk       = __hip_atomic_load(&sq_sunk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    int64_t num_active_sq_entries = static_cast<int64_t>(db_touched) - static_cast<int64_t>(sunk);
    if (num_active_sq_entries < 0) {
      continue;
    }

    uint64_t num_free_entries = min(static_cast<uint32_t>(sq_wqe_cnt), cq_cnt) -
                                static_cast<uint64_t>(num_active_sq_entries);
    uint64_t num_entries_until_wave_last_entry = wave_sq_counter + num_active_lanes - db_touched;

    if (num_free_entries > num_entries_until_wave_last_entry) {
      break;
    }

    xsc_quiet();
  }
}

__device__ __forceinline__ void QueuePair::xsc_wait_for_db_touched_eq(uint64_t target_sq_counter) {
  uint64_t db_touched {0};
  do {
    db_touched = __hip_atomic_load(&sq_db_touched, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } while (db_touched != target_sq_counter);
}

__device__ __forceinline__ void QueuePair::xsc_ring_doorbell(uint64_t wave_sq_counter, uint8_t num_wqes) {
  xsc_wait_for_db_touched_eq(wave_sq_counter);

  xsc_ring_sq_db(wave_sq_counter + num_wqes);

  __hip_atomic_fetch_add((uint64_t*)&quiet_posted, num_wqes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&sq_db_touched, wave_sq_counter + num_wqes, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ void QueuePair::xsc_post_wqe_rma(int32_t size, uintptr_t laddr,
    uintptr_t raddr, uint8_t opcode, int flag) {
  uint64_t activemask          = get_active_lane_mask();
  uint8_t  num_active_lanes    = get_active_lane_count(activemask);
  uint8_t  my_logical_lane_id  = get_active_lane_num(activemask);
  bool     is_leader           = {my_logical_lane_id == 0};
  uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;

  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                                             __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  uint64_t my_sq_counter = wave_sq_counter + my_logical_lane_id;
  uint64_t my_sq_index   = my_sq_counter & (sq_wqe_cnt - 1);

  xsc_wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  xsc_build_rma_wqe(my_sq_counter, my_sq_index, laddr, raddr, size, opcode, true, flag);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  if (is_leader) {
    xsc_ring_doorbell(wave_sq_counter, num_wqes);
  }
}

/*
 * AMO：MS200s 没有 RDMA atomic。
 *   - non-fetch FA / SWAP：替换为 8B RDMA WRITE inline，把 atomic_data 写到远端（"写值"语义）。
 *     只有当目标在本轮通信前已清零且只有一个写者时，"add" 才等价于 "write"（DeepEP LL 的 count/flag）；
 *     其他场景调用方必须改为写绝对值（DeepEP normal 模式 head/tail 已改为 rocshmem_*_atomic_set）。
 *   - fetch / CAS：无法用 WRITE 模拟，直接报错退出。
 */
__device__ uint64_t QueuePair::xsc_post_wqe_amo(int32_t size, uintptr_t raddr, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, bool fetching) {
  if (fetching || opcode == gda_op_atomic_cs) {
    printf("rocshmem::gda::xsc fetching/CAS atomics are not supported on MS200s "
           "(opcode=%u fetching=%d)\n", opcode, fetching);
    abort();
    return 0;
  }

  uint64_t activemask          = get_active_lane_mask();
  uint8_t  num_active_lanes    = get_active_lane_count(activemask);
  uint8_t  my_logical_lane_id  = get_active_lane_num(activemask);
  bool     is_leader           = {my_logical_lane_id == 0};
  uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;

  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  uint64_t my_sq_counter = wave_sq_counter + my_logical_lane_id;
  uint64_t my_sq_index   = my_sq_counter & (sq_wqe_cnt - 1);

  xsc_wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  uint32_t len = (size == sizeof(int32_t)) ? sizeof(int32_t) : sizeof(int64_t);
  xsc_build_write_inline_wqe(my_sq_counter, my_sq_index, raddr, &atomic_data, len, true);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  if (is_leader) {
    xsc_ring_doorbell(wave_sq_counter, num_wqes);
  }
  return 0;
}

/******************************************************************************
 *************************** DP (SINGLE LANE) PATH ****************************
 *****************************************************************************/
/*
 * 单 lane 提交、按 sq_wqe_writed 顺序 ring doorbell。
 *
 * 与 mlx5/shca 的 dp 路径（ce=0 不产生 CQE、无流控）不同：MS200s QP/CQ 深度上限 1024，
 * LL 场景在途 WQE 可能超过深度，这里每个 WQE 都置 ce=1 产生 CQE，并在预留 SQ 槽位后
 * 用 xsc_dp_wait_for_free_slot 做流控（outstanding < min(SQ 深度, CQ 深度)，同时保证
 * CQ 不会 overrun）。多个 warp 可能并发向同一 QP 提交，CQ 的消费用 xsc_cq_lock 互斥。
 * TODO(xsc): 每个 WQE 一个 CQE 会多一次网卡对显存的 32B 写；调通后可改为每 N 个
 *            WQE 置一次 ce=1、按 N 推进 quiet_completed 来摊薄开销。
 */

/* 单次收割可用的 CQE（非阻塞）：拿不到锁直接返回，由持锁者推进 quiet_completed */
__device__ void QueuePair::xsc_try_reap_cqes() {
  uint32_t expected = 0;
  if (!__hip_atomic_compare_exchange_strong(&xsc_cq_lock, &expected, 1u,
        __ATOMIC_ACQUIRE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
    return;
  }

  uint64_t posted = __hip_atomic_load(&quiet_posted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  uint64_t completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

  uint64_t processed = 0;
  for (uint64_t consumer = completed; consumer < posted; ++consumer) {
    volatile uint8_t *cqe = xsc_cqe_ptr(xsc_cq_buf, consumer & (cq_cnt - 1));
    if (!xsc_cqe_is_valid(cqe, consumer, cq_log_cnt)) {
      break;
    }
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    xsc_check_cqe(cqe, consumer);
    processed++;
  }

  if (processed > 0) {
    uint64_t new_completed = completed + processed;
    xsc_ring_cq_db(new_completed);
    __hip_atomic_store(&quiet_completed, new_completed, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }

  __hip_atomic_store(&xsc_cq_lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

/*
 * SQ/CQ 流控：等到本 WQE 槽位（my_sq_counter % depth）的上一个占用者已完成。
 * 条件 my_sq_counter - completed < limit 等价于 completed > my_sq_counter - depth。
 * 最小未完成计数对应的线程必然满足条件（counter == completed 时差值为 0），
 * 按 turn 顺序 ring doorbell 后其 CQE 推进 completed，依次解锁后续线程，不会死锁。
 */
__device__ __forceinline__ void QueuePair::xsc_dp_wait_for_free_slot(uint64_t my_sq_counter) {
  const uint64_t limit = min(static_cast<uint32_t>(sq_wqe_cnt), cq_cnt);
  while (true) {
    uint64_t completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (my_sq_counter - completed < limit) {
      break;
    }
    xsc_try_reap_cqes();
  }
}

__device__ void QueuePair::xsc_post_wqe_rma_dp_single_lane(int32_t size, uintptr_t laddr,
    uintptr_t raddr, uint8_t opcode) {
  uint64_t my_sq_counter = __hip_atomic_fetch_add(&sq_posted, 1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
  uint64_t my_sq_index = my_sq_counter & (sq_wqe_cnt - 1);

  xsc_dp_wait_for_free_slot(my_sq_counter);

  xsc_build_rma_wqe(my_sq_counter, my_sq_index, laddr, raddr, size, opcode, true, 0);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  uint64_t wqe_writed {0};
  do {
    wqe_writed = __hip_atomic_load(&sq_wqe_writed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } while (wqe_writed != my_sq_counter);

  xsc_ring_sq_db(my_sq_counter + 1);

  /* 在持有 turn 时递增，保证 quiet_posted 与 doorbell 顺序一致 */
  __hip_atomic_fetch_add((uint64_t*)&quiet_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&sq_wqe_writed, my_sq_counter + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ void QueuePair::xsc_post_wqe_amo_dp_single_lane(int32_t size, uintptr_t raddr, uint8_t opcode,
    int64_t atomic_data, int64_t atomic_cmp, bool fetching) {
  if (fetching || opcode == gda_op_atomic_cs) {
    printf("rocshmem::gda::xsc fetching/CAS atomics are not supported on MS200s "
           "(opcode=%u fetching=%d)\n", opcode, fetching);
    abort();
    return;
  }

  uint64_t my_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  uint64_t my_sq_index = my_sq_counter & (sq_wqe_cnt - 1);

  xsc_dp_wait_for_free_slot(my_sq_counter);

  uint32_t len = (size == sizeof(int32_t)) ? sizeof(int32_t) : sizeof(int64_t);
  xsc_build_write_inline_wqe(my_sq_counter, my_sq_index, raddr, &atomic_data, len, true);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);

  uint64_t wqe_writed {0};
  do {
    wqe_writed = __hip_atomic_load(&sq_wqe_writed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } while (wqe_writed != my_sq_counter);

  xsc_ring_sq_db(my_sq_counter + 1);

  __hip_atomic_fetch_add((uint64_t*)&quiet_posted, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(&sq_wqe_writed, my_sq_counter + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/* dp 路径的 quiet：阻塞直到所有已提交 WQE 完成（dp 每个 WQE 都产生 CQE，必然收敛） */
__device__ void QueuePair::xsc_quiet_dp_single_lane() {
  while (true) {
    uint64_t posted = __hip_atomic_load(&quiet_posted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    uint64_t completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (completed >= posted) {
      break;
    }
    xsc_try_reap_cqes();
  }
}

}  // namespace rocshmem
