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

#include "queue_pair.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>

#include "backend_gda.hpp"
#include "constants.hpp"
#include "util.hpp"

namespace rocshmem {

QueuePair::QueuePair(struct ibv_pd* pd, int gda_provider) {
  int access = IBV_ACCESS_LOCAL_WRITE
             | IBV_ACCESS_REMOTE_WRITE
             | IBV_ACCESS_REMOTE_READ
             | IBV_ACCESS_REMOTE_ATOMIC;

  if (envvar::gda::pcie_relaxed_ordering) {
    access |= IBV_ACCESS_RELAXED_ORDERING;
  }
  if (gda_provider == GDAProvider::XSC) {
    access &= ~IBV_ACCESS_REMOTE_ATOMIC;  // MS200s 不支持 RDMA atomic
  }
  allocator.allocate((void**)&nonfetching_atomic, 8);
  allocator.allocate((void**)&fetching_atomic, 8 * FETCHING_ATOMIC_CNT);
  allocator.allocate((void**)&fetching_atomic_freelist, sizeof(FreeListT*));
  new (fetching_atomic_freelist) FreeListT();

  CHECK_HIP(hipMemset(nonfetching_atomic, 0, 8));
  CHECK_HIP(hipMemset(fetching_atomic, 0, 8 * FETCHING_ATOMIC_CNT));

  mr_nonfetching_atomic = ibv.reg_mr(pd, nonfetching_atomic, 8, access);
  CHECK_NNULL(mr_nonfetching_atomic, "ibv_reg_mr");

  mr_fetching_atomic = ibv.reg_mr(pd, fetching_atomic, 8 * FETCHING_ATOMIC_CNT, access);
  CHECK_NNULL(mr_fetching_atomic, "ibv_reg_mr");

  if (gda_provider == GDAProvider::MLX5) {
    nonfetching_atomic_lkey = htobe32(mr_nonfetching_atomic->lkey);
    fetching_atomic_lkey = htobe32(mr_fetching_atomic->lkey);
  } else {
    nonfetching_atomic_lkey = mr_nonfetching_atomic->lkey;
    fetching_atomic_lkey = mr_fetching_atomic->lkey;
  }

  int deviceId;
  CHECK_HIP(hipGetDevice(&deviceId));
  int wf_size = get_wf_size(deviceId);
  for(int i{0}; i < FETCHING_ATOMIC_CNT; i+=wf_size) {
    fetching_atomic_freelist->push_back(fetching_atomic + i);
  }

  // 控制是否需要刷新hdp
  const char* hdpDisableFlushEnv = getenv("ROCSHMEM_DISABLE_HDP_FLUSH");
  if (hdpDisableFlushEnv == NULL || strcmp(hdpDisableFlushEnv, "1") != 0) {
    hipError_t hdp_err = hipDeviceGetAttribute((int*)&gpuHdpReg, hipDeviceAttributeHdpMemFlushCntl, deviceId);
    if (hdp_err != hipSuccess) {
      gpuHdpReg = nullptr;
    }
  }

  /* Set Correct opcodes for each NIC */
  switch (gda_provider) {
#if defined(GDA_IONIC)
  case GDAProvider::IONIC:
    gda_op_rdma_write = IONIC_V2_OP_RDMA_WRITE;
    gda_op_rdma_read  = IONIC_V2_OP_RDMA_READ;
    gda_op_atomic_fa  = IONIC_V2_OP_ATOMIC_FA;
    gda_op_atomic_cs  = IONIC_V2_OP_ATOMIC_CS;
    break;
#endif //defined(GDA_IONIC)
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    gda_op_rdma_write = BNXT_RE_WR_OPCD_RDMA_WRITE;
    gda_op_rdma_read  = BNXT_RE_WR_OPCD_RDMA_READ;
    gda_op_atomic_fa  = BNXT_RE_WR_OPCD_ATOMIC_FA;
    gda_op_atomic_cs  = BNXT_RE_WR_OPCD_ATOMIC_CS;
    break;
#endif //defined(GDA_BNXT)
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
    gda_op_rdma_write = MLX5_OPCODE_RDMA_WRITE;
    gda_op_rdma_read  = MLX5_OPCODE_RDMA_READ;
    gda_op_atomic_fa  = MLX5_OPCODE_ATOMIC_FA;
    gda_op_atomic_cs  = MLX5_OPCODE_ATOMIC_CS;
    break;
#endif //defined(GDA_MLX5)
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    gda_op_rdma_write = IBV_WR_RDMA_WRITE;
    gda_op_rdma_read  = IBV_WR_RDMA_READ;
    gda_op_atomic_fa  = IBV_WR_ATOMIC_FETCH_AND_ADD;
    gda_op_atomic_cs  = IBV_WR_ATOMIC_CMP_AND_SWP;
    break;
#endif //defined(GDA_SHCA)
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    gda_op_rdma_write = XSCDV_MSG_OPCODE_RDMA_WRITE;
    gda_op_rdma_read  = XSCDV_MSG_OPCODE_RDMA_READ;
    /* MS200s 无 atomic，这两个 opcode 只用于在 xsc_post_wqe_amo 中区分 FA / CAS */
    gda_op_atomic_fa  = XSCDV_MSG_OPCODE_RDMA_ATOMIC_FETCH_AND_ADD;
    gda_op_atomic_cs  = XSCDV_MSG_OPCODE_RDMA_ATOMIC_CMP_AND_SWAP;
    break;
#endif //defined(GDA_XSC)
  default:
    assert(false /* invalid nic provider */);
  }
  gda_provider_ = gda_provider;
}

QueuePair::~QueuePair() {
  int err;

  err = ibv.dereg_mr(mr_nonfetching_atomic);
  CHECK_ZERO(err, "ibv_dereg_mr (nonfetching_atomic)");

  err = ibv.dereg_mr(mr_fetching_atomic);
  CHECK_ZERO(err, "ibv_dereg_mr (fetching_atomic)");

  allocator.deallocate((void*)nonfetching_atomic);
  allocator.deallocate((void*)fetching_atomic);

  fetching_atomic_freelist->~FreeListT();
  allocator.deallocate((void*)fetching_atomic_freelist);
}

/******************************************************************************
 ************************ PROVIDER-SPECIFIC HELPERS ***************************
 *****************************************************************************/
__device__ __forceinline__ void QueuePair::check_link_up() {
  if (__builtin_expect(link_down != 0, 0)) {
    printf("rocshmem::gda: RDMA op on unconnected QP (qpn=%u). ROCSHMEM_GDA_RAIL_ONLY=1 only "
           "connects same-rail peers; a cross-rail peer was targeted\n", qp_num);
    abort();
  }
}

__device__ void QueuePair::post_wqe_rma(int pe, int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode, Collectivity cy, int flag) {
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_IONIC)
  case GDAProvider::IONIC:
    ionic_post_wqe_rma(pe, size, laddr, raddr, opcode, cy);
    return;
#endif
  default:
    post_wqe_rma_turn(pe, size, laddr, raddr, opcode, cy, flag);
  }
}

__device__ void QueuePair::post_wqe_rma_turn(int pe, int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode, Collectivity cy, int flag) {
  if (cy == THREAD) {
    bool need_turn {true};
    uint64_t turns = __ballot(need_turn);
    while (turns) {
      uint8_t lane = __ffsll((unsigned long long)turns) - 1;
      int pe_turn = __shfl(pe, lane);
      if (pe_turn == pe) {
        post_wqe_rma_mt(pe, size, laddr, raddr, opcode, flag);
        need_turn = false;
      }
      turns = __ballot(need_turn);
    }
  } else {
    if (is_thread_zero_in_wave()) {
      post_wqe_rma_mt(pe, size, laddr, raddr, opcode, flag);
    }
  }
}

__device__ void QueuePair::post_wqe_rma_mt(int pe, int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode, int flag) {
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
    mlx5_post_wqe_rma(size, laddr, raddr, opcode, flag);
    return;
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    shca_post_wqe_rma(size, laddr, raddr, opcode, flag);
    return;
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    xsc_post_wqe_rma(size, laddr, raddr, opcode, flag);
    return;
#endif
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    bnxt_post_wqe_rma(pe, size, laddr, raddr, opcode);
    return;
#endif
  default:
    assert(false /* invalid nic provider */);
  }
}

__device__ void QueuePair::post_wqe_rma_single(int32_t size, uintptr_t laddr, uintptr_t raddr, uint8_t opcode, bool ring_db) {
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    return bnxt_post_wqe_rma_single(size, laddr, raddr, opcode, ring_db);
#endif
  case GDAProvider::IONIC:
  case GDAProvider::MLX5:
  case GDAProvider::SHCA:
  case GDAProvider::XSC:
  default:
    assert(false /* invalid nic provider */);
  }
}

__device__ uint64_t QueuePair::post_wqe_amo(int pe, int32_t size, uintptr_t raddr, uint8_t opcode,
                                            int64_t atomic_data, int64_t atomic_cmp, bool fetching) {
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
    return mlx5_post_wqe_amo(size, raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    return shca_post_wqe_amo(size, raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    return xsc_post_wqe_amo(size, raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    return bnxt_post_wqe_amo(raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
#if defined(GDA_IONIC)
  case GDAProvider::IONIC:
    return ionic_post_wqe_amo(pe, size, raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
  default:
    assert(false /* invalid nic provider */);
    return 0;
  }
}

__device__ uint64_t QueuePair::post_wqe_amo_single(uintptr_t raddr, uint8_t opcode,
                                                   int64_t atomic_data, int64_t atomic_cmp,
                                                   bool fetching) {
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    return bnxt_post_wqe_amo_single(raddr, opcode, atomic_data, atomic_cmp, fetching);
#endif
  case GDAProvider::MLX5:
  case GDAProvider::SHCA:
  case GDAProvider::XSC:
  case GDAProvider::IONIC:
  default:
    assert(false /* invalid nic provider */);
    return 0;
  }
}

__device__ void QueuePair::quiet(Collectivity cy) {
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
    if (cy == THREAD || is_thread_zero_in_wave()) {
      mlx5_quiet();
    }
    return;
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    if (cy == THREAD || is_thread_zero_in_wave()) {
      shca_quiet();
    }
    return;
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    if (cy == THREAD || is_thread_zero_in_wave()) {
      xsc_quiet();
    }
    return;
#endif
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    if (cy == THREAD || is_thread_zero_in_wave()) {
      bnxt_quiet();
    }
    return;
#endif
#if defined(GDA_IONIC)
  case GDAProvider::IONIC:
    ionic_quiet();
    return;
#endif
  default:
    assert(false /* invalid nic provider */);
  }
}

__device__ void QueuePair::quiet_single() {
  switch (gda_provider_) {
#if defined(GDA_BNXT)
  case GDAProvider::BNXT:
    bnxt_quiet_single();
    return;
#endif
  case GDAProvider::MLX5:
  case GDAProvider::SHCA:
  case GDAProvider::XSC:
  case GDAProvider::IONIC:
  default:
    assert(false /* invalid nic provider */);
  }
}

__device__ void QueuePair::quiet_dp_single_lane() {
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
  if (is_thread_zero_in_wave()) {
    mlx5_quiet_dp_single_lane();
  }
  return;
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    if (is_thread_zero_in_wave()) {
      shca_quiet_dp_single_lane();
    }
    return;
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    if (is_thread_zero_in_wave()) {
      xsc_quiet_dp_single_lane();
    }
    return;
#endif
  default:
    assert(false /* invalid nic provider */);
  }
}

/******************************************************************************
 ****************************** SHMEM INTERFACE *******************************
 *****************************************************************************/
__device__ void QueuePair::put_nbi(void *dest, const void *source, size_t nelems, int pe, int flag, Collectivity cy) {
  uintptr_t src = reinterpret_cast<uintptr_t>(source);
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  post_wqe_rma(pe, nelems, src, dst, gda_op_rdma_write, cy, flag);
}

__device__ void QueuePair::put_nbi_single(void *dest, const void *source, size_t nelems, bool ring_db) {
  uintptr_t src = reinterpret_cast<uintptr_t>(source);
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  post_wqe_rma_single(nelems, src, dst, gda_op_rdma_write, ring_db);
}

__device__ void QueuePair::put_nbi_dp(void *dest, const void *source, size_t nelems) {
  uintptr_t src = reinterpret_cast<uintptr_t>(source);
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
  mlx5_post_wqe_rma_dp_single_lane(nelems, src, dst, gda_op_rdma_write);
  return;
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    shca_post_wqe_rma_dp_single_lane(nelems, src, dst, gda_op_rdma_write);
    return;
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    xsc_post_wqe_rma_dp_single_lane(nelems, src, dst, gda_op_rdma_write);
    return;
#endif
  default:
  assert(false /* invalid nic provider */);
  }
}

__device__ void QueuePair::get_nbi(void *dest, const void *source, size_t nelems, int pe, Collectivity cy) {
  uintptr_t src = reinterpret_cast<uintptr_t>(source);
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  post_wqe_rma(pe, nelems, dst, src, gda_op_rdma_read, cy);
}

__device__ int64_t QueuePair::atomic_cas(void *dest, int64_t atomic_data, int64_t atomic_cmp, int pe) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  return post_wqe_amo(pe, sizeof(int64_t), dst, gda_op_atomic_cs, atomic_data, atomic_cmp, true);
}

__device__ int64_t QueuePair::atomic_cas_nofetch(void *dest, int64_t atomic_data, int64_t atomic_cmp, int pe) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  return post_wqe_amo(pe, sizeof(int64_t), dst, gda_op_atomic_cs, atomic_data, atomic_cmp, false);
}

__device__ int64_t QueuePair::atomic_fetch(void *dest, int64_t atomic_data, int64_t atomic_cmp, int pe) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  return post_wqe_amo(pe, sizeof(int64_t), dst, gda_op_atomic_fa, atomic_data, atomic_cmp, true);
}

__device__ void QueuePair::atomic_nofetch(void *dest, int64_t atomic_data, int64_t atomic_cmp, int pe) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  post_wqe_amo(pe, sizeof(int64_t), dst, gda_op_atomic_fa, atomic_data, atomic_cmp, false);
}

__device__ void QueuePair::atomic_nofetch_dp(void *dest, int64_t atomic_data, int64_t atomic_cmp, int pe) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  check_link_up();
  switch (gda_provider_) {
#if defined(GDA_MLX5)
  case GDAProvider::MLX5:
  mlx5_post_wqe_amo_dp_single_lane(sizeof(int64_t), dst, gda_op_atomic_fa, atomic_data, atomic_cmp, false);
  return;
#endif
#if defined(GDA_SHCA)
  case GDAProvider::SHCA:
    shca_post_wqe_amo_dp_single_lane(sizeof(int64_t), dst, gda_op_atomic_fa, atomic_data, atomic_cmp, false);
    return;
#endif
#if defined(GDA_XSC)
  case GDAProvider::XSC:
    xsc_post_wqe_amo_dp_single_lane(sizeof(int64_t), dst, gda_op_atomic_fa, atomic_data, atomic_cmp, false);
    return;
#endif
  default:
    assert(false /* invalid nic provider */);
}
}
__device__ void QueuePair::atomic_nofetch_single(void *dest, int64_t value) {
  uintptr_t dst = reinterpret_cast<uintptr_t>(dest);
  post_wqe_amo_single(dst, gda_op_atomic_fa, value, 0, false);
}

}  // namespace rocshmem
