/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include "gda/queue_pair.hpp"
#include "util.hpp"
#include "containers/free_list_impl.hpp"
#include "gda/endian.hpp"
#include "segment_builder_mlx5.hpp"

namespace rocshmem {

__device__ __forceinline__ void QueuePair::mlx5_check_cqe_error(
    const volatile mlx5_cqe64 *cqe, uint8_t opcode, uint64_t cq_index) {
  if (opcode == MLX5_CQE_REQ_ERR || opcode == MLX5_CQE_RESP_ERR ||
      opcode == MLX5_CQE_SIG_ERR) {
    const volatile mlx5_err_cqe *ecqe = reinterpret_cast<const volatile mlx5_err_cqe*>(cqe);
    uint16_t wqe_be = ecqe->wqe_counter;
    uint16_t wqe = __builtin_bswap16(wqe_be);
    printf("rocshmem::gda: MLX5 CQE error qp=%u cq=%llu opcode=%u "
           "syndrome=0x%x vendor_synd=0x%x wqe=%u\n",
           qp_num, (unsigned long long)cq_index, (unsigned)opcode,
           (unsigned)ecqe->syndrome, (unsigned)ecqe->vendor_err_synd,
           (unsigned)wqe);
    abort();
  }
}

__device__ void QueuePair::mlx5_ring_doorbell(uint64_t db_val, uint64_t my_sq_counter) {
  __hip_atomic_store(const_cast<uint32_t*>(dbrec),
                     __builtin_bswap32(static_cast<uint32_t>(my_sq_counter & 0xFFFFu)),
                     __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();

  Mlx5UarState* uar = mlx5_uar_state;
  if (uar != nullptr) {
    while (__hip_atomic_exchange(&uar->lock, 1u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
    }
    uint64_t base_addr = db.uint;
    uint32_t off = (mlx5_bf_bufsize > 0) ? uar->bf_offset : 0u;
    uint64_t* target = reinterpret_cast<uint64_t*>(base_addr ^ static_cast<uint64_t>(off));
    __hip_atomic_store(target, db_val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    if (mlx5_bf_bufsize > 0) {
      uar->bf_offset = off ^ 0x100u;
    }
    __threadfence_system();
    __hip_atomic_store(&uar->lock, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  } else {
    __hip_atomic_store(db.ptr, db_val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    if (mlx5_bf_bufsize > 0) {
      uint64_t db_uint = __hip_atomic_load(&db.uint, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      db_uint ^= 0x100;
      __hip_atomic_store(&db.uint, db_uint, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ void QueuePair::mlx5_quiet() {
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
        done = __hip_atomic_compare_exchange_strong(&quiet_active, &active, active + quiet_amount, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (done) {
          wave_cq_consumer = __hip_atomic_fetch_add((uint64_t*)&cq_consumer, quiet_amount, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
      done = __shfl(done, leader_phys_lane_id);
    }
    wave_cq_consumer = __shfl(wave_cq_consumer, leader_phys_lane_id);
    uint64_t my_cq_consumer = wave_cq_consumer + my_logical_lane_id;
    uint64_t my_cq_index = my_cq_consumer % cq_cnt;

    if (my_logical_lane_id < quiet_amount) {
      volatile mlx5_cqe64 *cqe_entry = &cq_buf[my_cq_index];
      uint16_t be_wqe_counter{0};
      uint8_t op_own{0};
      uint8_t owner_bit = (my_cq_consumer >> cq_log_cnt) & 1;
      bool vote_failed{true};

      while (vote_failed) {
        op_own = __hip_atomic_load(const_cast<uint8_t*>(&cqe_entry->op_own),
                                   __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        bool cqe_ready = ((op_own & 1) == owner_bit) &&
                         ((op_own >> 4) != MLX5_CQE_INVALID);
        if (cqe_ready) {
          be_wqe_counter = *((volatile uint16_t*)&cqe_entry->wqe_counter);
          mlx5_check_cqe_error(cqe_entry, op_own >> 4, my_cq_consumer);
        }
        uint64_t votes = __ballot(cqe_ready);
        vote_failed = __popcll(votes) < quiet_amount;
      }

      uint16_t wqe_counter;
      swap_endian_store(const_cast<uint16_t*>(&wqe_counter), reinterpret_cast<uint16_t>(be_wqe_counter));
      uint64_t wqe_id = outstanding_wqes[wqe_counter % OUTSTANDING_TABLE_SIZE];
      __hip_atomic_fetch_max(&wqe_broadcast[wavefront_id], wqe_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      uint8_t mlx5_invld_bits = MLX5_CQE_INVALID << 4 | owner_bit;
      *((volatile uint8_t*)&cqe_entry->op_own) = mlx5_invld_bits;
      __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }
    __syncwarp(activemask);
    if (is_leader) {
      uint64_t completed {0};
      do {
        completed = __hip_atomic_load(&quiet_completed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      } while (completed != wave_cq_consumer);

      __hip_atomic_store(const_cast<uint32_t*>(cq_dbrec),
                         __builtin_bswap32(static_cast<uint32_t>((wave_cq_consumer + quiet_amount) & 0xFFFFFFu)),
                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
      __atomic_signal_fence(__ATOMIC_SEQ_CST);

      uint64_t sunk_wqe_id = wqe_broadcast[wavefront_id];
      __hip_atomic_fetch_max(&sq_sunk, sunk_wqe_id + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_fetch_add((uint64_t*)&quiet_completed, quiet_amount, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncwarp(activemask);
  }
}

__device__ __forceinline__ void QueuePair::mlx5_wait_for_free_sq_slots(
    uint64_t wave_sq_counter, uint8_t num_active_lanes) {
  while (true) {
    uint64_t db_touched = __hip_atomic_load(&sq_db_touched,
                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    uint64_t sunk       = __hip_atomic_load(&sq_sunk,
                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    int64_t num_active_sq_entries =
        static_cast<int64_t>(db_touched) -
        static_cast<int64_t>(sunk);

    if (num_active_sq_entries < 0) {
      continue;
    }

    uint64_t num_free_entries =
        min(sq_wqe_cnt, cq_cnt) -
        static_cast<uint64_t>(num_active_sq_entries);

    uint64_t num_entries_until_wave_last_entry =
        wave_sq_counter + num_active_lanes - db_touched;

    if (num_free_entries >= num_entries_until_wave_last_entry) {
      break;
    }

    mlx5_quiet();
  }
}

__device__ __forceinline__ void QueuePair::mlx5_build_rma_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t laddr,
    uintptr_t raddr, int32_t size, uint8_t opcode, int flag) {
  outstanding_wqes[my_sq_counter % OUTSTANDING_TABLE_SIZE] = my_sq_counter;

  SegmentBuilder_MLX5 seg_build(my_sq_index, sq_buf);

  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num,
                            MLX5_WQE_CTRL_CQ_UPDATE, 3, 0, 0);
  seg_build.update_raddr_seg(raddr, rkey);

  if (size <= inline_threshold && opcode == gda_op_rdma_write) {
    seg_build.update_inl_data_seg(reinterpret_cast<const void*>(laddr), size);
  } else {
    seg_build.update_data_seg(laddr, size, select_local_lkey(laddr, size, flag != 0));
  }
}

__device__ __forceinline__ void QueuePair::mlx5_wait_for_db_touched_eq(
    uint64_t target_sq_counter) {
  uint64_t db_touched {0};
  do {
    db_touched = __hip_atomic_load(&sq_db_touched,
                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  } while (db_touched != target_sq_counter);
}

__device__ __forceinline__ void QueuePair::mlx5_ring_doorbell(
    uint64_t wave_sq_counter, uint8_t num_wqes) {
  mlx5_wait_for_db_touched_eq(wave_sq_counter);

  uint8_t *base_ptr = reinterpret_cast<uint8_t*>(sq_buf);
  uint64_t* ctrl_wqe_8B_for_db =
      reinterpret_cast<uint64_t*>(&base_ptr[64 *
        ((wave_sq_counter + num_wqes - 1) % sq_wqe_cnt)]);

  mlx5_ring_doorbell(*ctrl_wqe_8B_for_db, wave_sq_counter + num_wqes);

  __hip_atomic_fetch_add((uint64_t*)&quiet_posted, num_wqes,
    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

  __hip_atomic_store(&sq_db_touched, wave_sq_counter + num_wqes,
    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ void QueuePair::mlx5_post_wqe_rma(int32_t size, uintptr_t laddr,
    uintptr_t raddr, uint8_t opcode, int flag) {
  uint64_t activemask          = get_active_lane_mask();
  uint8_t  num_active_lanes    = get_active_lane_count(activemask);
  uint8_t  my_logical_lane_id  = get_active_lane_num(activemask);
  bool     is_leader           = {my_logical_lane_id == 0};
  uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;
  uint64_t my_sq_counter   = 0;
  uint64_t my_sq_index     = 0;

  // 1. Leader allocates SQ entries for the whole wave
  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                      __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  my_sq_counter   = wave_sq_counter + my_logical_lane_id;
  my_sq_index     = my_sq_counter % sq_wqe_cnt;

  // 2. Wait for SQ space for the whole wave
  mlx5_wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  // 3. Build the WQE for this lane
  mlx5_build_rma_wqe(my_sq_counter, my_sq_index, laddr, raddr, size, opcode, flag);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  __threadfence_system();
  __syncwarp(activemask);

  // 4. Leader flushes HDP and rings doorbell for the wave.
  //    gpuHdpReg 在 ROCSHMEM_DISABLE_HDP_FLUSH=1 或属性查询失败时为 nullptr，
  //    需判空；该寄存器每个 QP 刷新一次即可，放进 leader 分支避免
  //    wave 内 64 条 lane 对同一 MMIO 地址重复写。
  if (is_leader) {
    if (gpuHdpReg != nullptr) {
      __hip_atomic_store(reinterpret_cast<uint32_t*>(gpuHdpReg), (uint32_t)0x1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    mlx5_ring_doorbell(wave_sq_counter, num_wqes);
  }
}

__device__ __forceinline__ uint64_t*
QueuePair::mlx5_allocate_wave_fetching_atomic_buffer(
    uint64_t wave_sq_counter, bool is_leader,
    uint64_t leader_phys_lane_id) {
  uint64_t* wave_fetch_atomic{nullptr};
  if (is_leader) {
    mlx5_wait_for_db_touched_eq(wave_sq_counter);

    auto res = fetching_atomic_freelist->pop_front();
    while (!res.success) {
      res = fetching_atomic_freelist->pop_front();
    }
    wave_fetch_atomic = res.value;
  }
  wave_fetch_atomic = (uint64_t*)__shfl((uint64_t)wave_fetch_atomic,
                        leader_phys_lane_id);
  return wave_fetch_atomic;
}

__device__ __forceinline__ void QueuePair::mlx5_build_amo_wqe(
    uint64_t my_sq_counter, uint64_t my_sq_index, uintptr_t raddr,
    uint8_t opcode, int64_t atomic_data, int64_t atomic_cmp, bool fetching,
    uint64_t *wave_fetch_atomic) {
  outstanding_wqes[my_sq_counter % OUTSTANDING_TABLE_SIZE] = my_sq_counter;

  SegmentBuilder_MLX5 seg_build(my_sq_index, sq_buf);
  seg_build.update_ctrl_seg(my_sq_counter, opcode, 0, qp_num,
                            MLX5_WQE_CTRL_CQ_UPDATE, 4, 0, 0);
  seg_build.update_raddr_seg(raddr, rkey);
  seg_build.update_atomic_seg(atomic_data, atomic_cmp);

  if (fetching) {
    seg_build.update_data_seg(reinterpret_cast<uintptr_t>(wave_fetch_atomic), 8, fetching_atomic_lkey);
  } else {
    seg_build.update_data_seg(reinterpret_cast<uintptr_t>(nonfetching_atomic), 8, nonfetching_atomic_lkey);
  }
}

__device__ uint64_t QueuePair::mlx5_post_wqe_amo(int32_t size,
    uintptr_t raddr, uint8_t opcode, int64_t atomic_data,
    int64_t atomic_cmp, bool fetching) {
  uint64_t activemask          = get_active_lane_mask();
  uint8_t  num_active_lanes    = get_active_lane_count(activemask);
  uint8_t  my_logical_lane_id  = get_active_lane_num(activemask);
  bool     is_leader           = {my_logical_lane_id == 0};
  uint64_t leader_phys_lane_id = get_first_active_lane_id(activemask);

  uint8_t  num_wqes        = num_active_lanes;
  uint64_t wave_sq_counter = 0;
  uint64_t my_sq_counter   = 0;
  uint64_t my_sq_index     = 0;

  // 1. Leader allocates SQ entries for the whole wave
  if (is_leader) {
    wave_sq_counter = __hip_atomic_fetch_add((uint64_t*)&sq_posted, num_wqes,
                      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  wave_sq_counter = __shfl(wave_sq_counter, leader_phys_lane_id);
  my_sq_counter   = wave_sq_counter + my_logical_lane_id;
  my_sq_index     = my_sq_counter % sq_wqe_cnt;

  // 2. Wait for SQ space for the whole wave
  mlx5_wait_for_free_sq_slots(wave_sq_counter, num_active_lanes);

  uint64_t* wave_fetch_atomic{nullptr};
  if (fetching) {
    wave_fetch_atomic = mlx5_allocate_wave_fetching_atomic_buffer(
        wave_sq_counter,
        is_leader,
        leader_phys_lane_id);
  }

  // 3. Build the WQE for this lane
  mlx5_build_amo_wqe(my_sq_counter, my_sq_index, raddr, opcode,
                     atomic_data, atomic_cmp, fetching,
                     wave_fetch_atomic + my_logical_lane_id);

  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  __threadfence_system();
  __syncwarp(activemask);

  // 4. Leader flushes HDP and rings doorbell for the wave
  if (is_leader) {
    if (gpuHdpReg != nullptr) {
      __hip_atomic_store(reinterpret_cast<uint32_t*>(gpuHdpReg), (uint32_t)0x1, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    mlx5_ring_doorbell(wave_sq_counter, num_wqes);
  }

  // 5. Fetch result if requested
  uint64_t ret{0};
  if (fetching) {
    mlx5_quiet();
    ret = wave_fetch_atomic[my_logical_lane_id];

    __atomic_signal_fence(__ATOMIC_SEQ_CST);

    if (is_leader) {
      fetching_atomic_freelist->push_back(wave_fetch_atomic);
    }
  }
  return ret;
}

}  // namespace rocshmem
