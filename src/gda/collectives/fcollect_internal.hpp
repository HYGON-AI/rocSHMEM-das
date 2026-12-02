// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include "rocshmem/rocshmem_common.hpp"

#if defined(__HIPCC__)
#define FCOLLECT_INTERNAL_HD __host__ __device__
#else
#define FCOLLECT_INTERNAL_HD
#endif

namespace rocshmem {
// PE-local outbound payload accounting. A charge spans bounded QP posting
// through payload CQ completion; no QP pointers or cross-WG participants.
struct FcollectByteCredits {
  static constexpr uint32_t byte_limit=1024*1024;
  enum Result { Acquired, Full, Busy };
  uint32_t used;

  FCOLLECT_INTERNAL_HD uint32_t snapshot() const {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(&used,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
#else
    return __atomic_load_n(&used,__ATOMIC_RELAXED);
#endif
  }
  FCOLLECT_INTERNAL_HD Result try_acquire(size_t bytes) {
    if(!bytes || bytes>byte_limit) return Full;
    uint32_t expected=snapshot();
    const auto amount=static_cast<uint32_t>(bytes);
    if(expected>byte_limit-amount) return Full;
#if defined(__HIP_DEVICE_COMPILE__)
    const bool acquired=__hip_atomic_compare_exchange_strong(&used,&expected,
        expected+amount,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
#else
    const bool acquired=__atomic_compare_exchange_n(&used,&expected,
        expected+amount,false,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED);
#endif
    return acquired?Acquired:Busy;
  }
  // Exactly one release follows each successful charge: either posting failed,
  // or the owning producer has observed its payload CQ completion.
  FCOLLECT_INTERNAL_HD void release(size_t bytes) {
#if defined(__HIP_DEVICE_COMPILE__)
    // DTK exposes scoped fetch_add; unsigned modular addition implements
    // subtraction while preserving the required agent/release ordering.
    __hip_atomic_fetch_add(&used,uint32_t{0}-static_cast<uint32_t>(bytes),__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
#else
    __atomic_fetch_add(&used,uint32_t{0}-static_cast<uint32_t>(bytes),__ATOMIC_RELEASE);
#endif
  }
};

using FcollectSendCredits=FcollectByteCredits;
class QueuePair;
#if defined(__HIPCC__)
__device__ bool fcollect_try_send(QueuePair *qp, void *dst, const void *src,
                                  size_t bytes, uint64_t *ticket);
__device__ void fcollect_release_send(size_t bytes);
#endif

// Private to one legal, non-overlapping team collective. No NIC registration
// needed: only its local WG leader accesses this metadata.
struct FcollectProgress {
  // Only the canonical world team's gate is used. Its pointer is shared by
  // built-in kernels and separately initialized device-bitcode modules.
  FcollectSendCredits send_credits;
  static constexpr size_t slice_bytes = 256 * 1024;
  static constexpr int window = FcollectSendCredits::byte_limit / slice_bytes;
  static_assert(window>0 && FcollectSendCredits::byte_limit%slice_bytes==0);
  // 0: free; 1: payload in flight; 2: payload complete, ready not yet posted;
  // 3: ready notification in flight. Only this team's leader touches entries.
  struct Descriptor {
    uint64_t ticket; size_t slice; int phase;
  };
  Descriptor inflight[ROCSHMEM_BARRIER_SYNC_SIZE][window];
  size_t next[ROCSHMEM_BARRIER_SYNC_SIZE];
  size_t notified[ROCSHMEM_BARRIER_SYNC_SIZE];
  size_t relayed[ROCSHMEM_BARRIER_SYNC_SIZE];
};

// Caller holds the SQ lock. A live ordinary SQ has fewer than 2^16
// uncompleted entries. Interpret CQ's last-completed index relative to post.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint64_t fcollect_completed_prefix(uint64_t post, uint16_t last, bool valid) {
  if (!valid || !post) return 0;
  const uint64_t age = uint16_t(uint16_t(post - 1) - last);
  return age < post ? post - age : 0;
}

}  // namespace rocshmem
#undef FCOLLECT_INTERNAL_HD
