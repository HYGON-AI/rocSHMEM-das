// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#if defined(USE_DAS)

namespace rocshmem {

// Proxy transfer boundaries.
// Proxy routing supplies a world PE and a QP row. Reuse the GDA transport's
// IPC selection and completion handling for every collective.
__device__ inline __noinline__ void GDAContext::internal_proxy_putmem_wg(void *dst, const void *src, size_t bytes,
                                                                         int peer, int qp_row, ActiveWFInfo &wf_info) {
  const int qp_index = qp_row * constmem.num_pes + peer;
  internal_putmem_wg(dst, src, bytes, peer, qp_index, wf_info);
}

// Reading uses the same PE/QP-row contract as the proxy send entry.
__device__ inline __noinline__ void GDAContext::internal_proxy_getmem_wg(void *dst, const void *src, size_t bytes,
                                                                         int peer, int qp_row, ActiveWFInfo &wf_info) {
  const int qp_index = qp_row * constmem.num_pes + peer;
  internal_getmem_wg(dst, src, bytes, peer, qp_index, wf_info);
}

// Ownership and buffer rules are shared by all collectives; scope only selects
// the existing blocking transport and its GPU participation requirements.
template <ThreadScope Scope, proxy::ProxyTransferPhase Phase>
__device__ __forceinline__ void GDAContext::internal_proxy_execute_transfer(
    const proxy::ProxyTransferTask &task, int qp_row, ActiveWFInfo &wf_info) {
  const auto step = proxy::GetProxyTransferStep(task, Phase, constmem.my_pe);

  if (step.action == proxy::ProxyTransferAction::None) {
    return;
  }

  if constexpr (Scope == ThreadScope::wg) {
    if (step.action == proxy::ProxyTransferAction::Read) {
      internal_proxy_getmem_wg(step.destination, step.source, step.bytes, step.peer, qp_row, wf_info);
    } else if (step.peer == constmem.my_pe) {
      memcpy_wg<MemcpyKind::Put>(step.destination, const_cast<void *>(step.source), step.bytes);
    } else {
      internal_proxy_putmem_wg(step.destination, step.source, step.bytes, step.peer, qp_row, wf_info);
    }
  } else {
    static_assert(Scope == ThreadScope::wave, "Proxy transfer execution supports WG and wave scopes");
    const int qp_index = qp_row * constmem.num_pes + step.peer;

    if (step.action == proxy::ProxyTransferAction::Read) {
      internal_getmem_wave(step.destination, step.source, step.bytes, step.peer, qp_index, wf_info);

      if constexpr (Phase == proxy::ProxyTransferPhase::Stage) {

        // Retain the wave staging publication used before the NIC reads it.
        memcpy_wave<MemcpyKind::Put>(step.destination, step.destination, step.bytes);
      }
    } else if (is_thread_zero_in_wave()) {
      internal_putmem(step.destination, step.source, step.bytes, step.peer, qp_index, wf_info);
    }
  }
}

// Complete one batch before the next stage consumes or overwrites its buffers.
// Algorithms supply the tasks in the batch, not their own synchronization dispatch.
template <ThreadScope Scope, typename Emit>
__device__ __forceinline__ void GDAContext::internal_proxy_transfer_phase(
    GDATeam *team_obj, int64_t *p_sync, ActiveWFInfo &wf_info, int64_t epoch, int qp_row, Emit emit) {
  emit();

  if constexpr (Scope == ThreadScope::wg) {
    internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch, qp_row);
  } else {
    static_assert(Scope == ThreadScope::wave, "Proxy transfer phases support WG and wave scopes");
    internal_proxy_sync_wave(team_obj, p_sync, wf_info, epoch);
  }
}

// Prepare source buffers, then publish the batch before sending.
template <ThreadScope Scope, typename Emit>
__device__ __forceinline__ void GDAContext::internal_proxy_stage_phase(
    GDATeam *team_obj, int64_t *p_sync, ActiveWFInfo &wf_info, int64_t epoch, int qp_row, Emit emit) {
  internal_proxy_transfer_phase<Scope>(team_obj, p_sync, wf_info, epoch, qp_row, emit);
}

// Send prepared data, then complete the batch before consumers read it.
template <ThreadScope Scope, typename Emit>
__device__ __forceinline__ void GDAContext::internal_proxy_send_phase(
    GDATeam *team_obj, int64_t *p_sync, ActiveWFInfo &wf_info, int64_t epoch, int qp_row, Emit emit) {
  internal_proxy_transfer_phase<Scope>(team_obj, p_sync, wf_info, epoch, qp_row, emit);
}

// Distribute received data, then finish readers before buffer reuse.
template <ThreadScope Scope, typename Emit>
__device__ __forceinline__ void GDAContext::internal_proxy_distribute_phase(
    GDATeam *team_obj, int64_t *p_sync, ActiveWFInfo &wf_info, int64_t epoch, int qp_row, Emit emit) {
  internal_proxy_transfer_phase<Scope>(team_obj, p_sync, wf_info, epoch, qp_row, emit);
}

}  // namespace rocshmem

#endif  // USE_DAS
