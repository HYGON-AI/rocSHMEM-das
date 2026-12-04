// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#if defined(USE_DAS)

namespace rocshmem {

namespace proxy {

// Preserve the original full-vector traversal; sliced reduce-scatter visits
// only this WG's interval within every destination block.
struct ProxyReductionRange {
  size_t block_elements;
  size_t total_elements;
  size_t element_offset;
  size_t element_count;
  bool is_partitioned_scatter;

  __device__ static ProxyReductionRange Make(int nelems, int peers, bool scatter, int elem_offset, int elem_count) {
    const size_t element_count = elem_count < 0 ? nelems : elem_count;
    return {static_cast<size_t>(nelems), scatter ? static_cast<size_t>(peers) * nelems : nelems,
            static_cast<size_t>(elem_offset), element_count,
            scatter && (elem_offset != 0 || element_count != static_cast<size_t>(nelems))};
  }

  __device__ int segment_count(int peers) const { return is_partitioned_scatter ? peers : 1; }

  __device__ size_t segment_begin(int segment) const {
    return is_partitioned_scatter ? segment * block_elements + element_offset : 0;
  }

  __device__ size_t segment_end(int segment) const {
    return is_partitioned_scatter ? segment_begin(segment) + element_count : total_elements;
  }
};

}  // namespace proxy

/*
 * Non-PXN allreduce: reduce local proxy segments, GET remote partials on
 * the root domain, then GET the completed segments and distribute via IPC.
 * Keep the original proxy ownership, QP rows and synchronization phases.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ __noinline__ void GDAContext::internal_reduce_wg_proxy_nopxn(T *dst, const T *src, int nelems, GDATeam *team_obj,
                                                     ActiveWFInfo &wf_info) {
  const int pe_start = team_obj->tinfo_wrt_world->pe_start;
  const int pe_size = team_obj->tinfo_wrt_world->size;
  const int local_size = constmem.ipc_shm_size;
  const int local_slot = ipcImpl_.shm_rank;
  const int node_count = pe_size / local_size;
  const int root_node_first = pe_start;
  const bool on_root_node = constmem.ipc_first_pe == root_node_first;
  long *p_sync = team_obj->reduce_pSync;
  T *p_wrk = reinterpret_cast<T *>(team_obj->pWrk);
  const int wg_id = get_flat_block_id();
  const int wg_size = get_flat_block_size();
  constexpr size_t MIN_BYTES_PER_PROXY = 64 * 1024;
  const size_t nbytes = static_cast<size_t>(nelems) * sizeof(T);
  const size_t useful_proxies = (nbytes + MIN_BYTES_PER_PROXY - 1) / MIN_BYTES_PER_PROXY;
  const int proxies = static_cast<int>(min(static_cast<size_t>(local_size), useful_proxies));
  const int proxy_chunk = (nelems + proxies - 1) / proxies;

  if (local_slot < proxies) {
    const int begin = local_slot * proxy_chunk;
    const int count = min(proxy_chunk, nelems - begin);
    internal_fused_ipc_reduce<T, Op>(dst + begin, src, begin, count, local_size, local_slot, wg_id, wg_size);
  }

  // Publish local partials before a remote proxy fetches them.
  threadfence_system();
  __syncthreads();
  internal_sync_wg(constmem.my_pe, pe_start, 1, pe_size, p_sync, wf_info);

  // The first node's proxies reduce matching partials from all other nodes.
  if (on_root_node && local_slot < proxies) {
    const int begin = local_slot * proxy_chunk;
    const int count = min(proxy_chunk, nelems - begin);
    const int tile_elems = max(1, static_cast<int>(ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / sizeof(T)));
    for (int node = 1; node < node_count; node++) {
      const int remote_proxy = pe_start + node * local_size + local_slot;
      for (int offset = 0; offset < count; offset += tile_elems) {
        const int tile = min(tile_elems, count - offset);
        const uint32_t qp_row = static_cast<uint32_t>(blockIdx.x) % num_qps_per_pe;
        const int qp_index = qp_row * constmem.num_pes + remote_proxy;
        internal_getmem_wg(p_wrk, dst + begin + offset, static_cast<size_t>(tile) * sizeof(T), remote_proxy, qp_index, wf_info);
        gda_compute_reduce<T, Op>(p_wrk, dst + begin + offset, tile, wg_id, wg_size);
      }
    }
  }

  internal_sync_wg(constmem.my_pe, pe_start, 1, pe_size, p_sync, wf_info);

  // Matching proxies fetch their final segment from the reduction node.
  if (!on_root_node && local_slot < proxies) {
    const int begin = local_slot * proxy_chunk;
    const int count = min(proxy_chunk, nelems - begin);
    const int root_proxy = root_node_first + local_slot;
    const uint32_t qp_row = static_cast<uint32_t>(blockIdx.x) % num_qps_per_pe;
    const int qp_index = qp_row * constmem.num_pes + root_proxy;
    internal_getmem_wg(dst + begin, dst + begin, static_cast<size_t>(count) * sizeof(T), root_proxy, qp_index, wf_info);
  }

  internal_sync_wg(constmem.my_pe, pe_start, 1, pe_size, p_sync, wf_info);

  // Assemble the complete result from local proxy segments.
  for (int slot = 0; slot < proxies; slot++) {
    if (slot == local_slot) continue;
    const int begin = slot * proxy_chunk;
    const int count = min(proxy_chunk, nelems - begin);
    const int local_proxy = constmem.ipc_first_pe + slot;
    internal_getmem_wg(dst + begin, dst + begin,
                       static_cast<size_t>(count) * sizeof(T), local_proxy,
                       local_proxy, wf_info);
  }

  internal_sync_wg(constmem.my_pe, pe_start, 1, pe_size, p_sync, wf_info);
}

/**
 * @brief Try the proxy allreduce path selected for the current NIC policy.
 *
 * @param team_obj Team and proxy layout metadata.
 * @param dest Reduction output buffer.
 * @param source Local contribution buffer.
 * @param nelems Number of elements.
 * @param wf_info Active workgroup metadata.
 * @return true when a proxy path completed the reduction and team barrier.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ bool GDAContext::internal_try_reduce_wg_proxy(GDATeam *team_obj, T *dest, const T *source,
                                                            int nelems, ActiveWFInfo &wf_info) {
  if (nelems <= 0) {
    return false;
  }

  const auto *info = team_obj->tinfo_wrt_world;
  if (!constmem.pxn_enabled) {
    // Preserve the validated unrestricted segmented algorithm and thresholds.
    const int local_size = constmem.ipc_shm_size;
    if (static_cast<size_t>(nelems) * sizeof(T) < kHierarchicalMinBytes || info->stride != 1 || local_size <= 1 ||
        constmem.ipc_stride != 1 || info->pe_start % local_size != 0 || info->size % local_size != 0 ||
        info->size <= local_size) {
      return false;
    }
    internal_reduce_wg_proxy_nopxn<T, Op>(dest, source, nelems, team_obj, wf_info);
  } else {
    if (proxy::SelectProxyCollectiveLayout(team_obj, info->pe_start, info->stride, team_obj->num_pes) ==
        proxy::ProxyCollectiveLayout::None) {
      return false;
    }
    internal_reduce_wg_ipc_domain_pxn<T, Op, false>(team_obj, dest, source, nelems);
  }
  barrier_wg(reinterpret_cast<rocshmem_team_t>(team_obj));
  return true;
}

// PXN allreduce and reduce-scatter share local reduction and domain exchange;
// only the output interval differs. Native reduce-scatter retains its ring.
template <typename T, ROCSHMEM_OP Op>
__device__ bool GDAContext::internal_try_reduce_scatter_wg_proxy(GDATeam *team_obj, T *dest, const T *source,
                                                                 int nelems, int elem_offset, int elem_count) {
  if (nelems <= 0) {
    return false;
  }

  const auto *info = team_obj->tinfo_wrt_world;
  if (!constmem.pxn_enabled) {
    const int local_size = constmem.ipc_shm_size;
    int local_slot = -1;
    if (!ipcImpl_.isIpcAvailable(constmem.my_pe, constmem.my_pe, &local_slot) || local_size <= 1 || info->stride != 1 ||
        constmem.ipc_stride != 1 || info->pe_start % local_size != 0 || team_obj->num_pes <= local_size ||
        team_obj->num_pes % local_size != 0 || nelems <= 1024) {
      return false;
    }
    if (hybrid_reduce_scatter_wg_nopxn<T, Op>(team_obj, dest, source, nelems, elem_offset, elem_count, info->pe_start,
                                        info->stride, team_obj->num_pes, team_obj->my_pe) != ROCSHMEM_SUCCESS) {
      LOGD_ERROR_ABORT("Non-PXN reduce-scatter ring failed");
    }
    // The original ring completes its own synchronization.
    return true;
  } else {
    if (proxy::SelectProxyCollectiveLayout(team_obj, info->pe_start, info->stride, team_obj->num_pes) ==
        proxy::ProxyCollectiveLayout::None) {
      return false;
    }
    internal_reduce_wg_ipc_domain_pxn<T, Op, true>(team_obj, dest, source, nelems, elem_offset, elem_count);
  }
  barrier_wg(reinterpret_cast<rocshmem_team_t>(team_obj));
  return true;
}

/**
 * @brief Reduce local team contributions before exchanging domain partials.
 *
 * Distinct owners reduce disjoint tiles concurrently in every IPC domain.
 * Root-domain owners fold incoming tiles and return the results to their peers.
 * Reduce-scatter copies only the caller's output interval through IPC.
 */
template <typename T, ROCSHMEM_OP Op, bool ReduceScatter>
__device__ __noinline__ void GDAContext::internal_reduce_wg_ipc_domain_pxn(GDATeam *team_obj, T *dest,
                                                                             const T *source, int nelems,
                                                                             int elem_offset, int elem_count) {
  constexpr size_t tile_elements = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / (2 * sizeof(T));
  T *partial = reinterpret_cast<T *>(team_obj->pWrk);
  T *received = partial + tile_elements;
  const auto *info = team_obj->tinfo_wrt_world;
  const auto view = proxy::GetProxyTeamView(team_obj, info->pe_start, info->stride, team_obj->num_pes);
  const auto range =
      proxy::ProxyReductionRange::Make(nelems, team_obj->num_pes, ReduceScatter, elem_offset, elem_count);
  const size_t wanted_begin = ReduceScatter ? static_cast<size_t>(team_obj->my_pe) * nelems : 0;
  const size_t wanted_end = wanted_begin + nelems;
  const uint64_t operation = team_obj->proxy_data_route_sequence + team_obj->pool_index_;
  const size_t total_bytes = range.total_elements * sizeof(T);
  const int requested = min(min(8, ROCSHMEM_BARRIER_SYNC_SIZE / view.ipc_domain_count),
                            static_cast<int>(max(size_t{1}, (total_bytes + 65535) / 65536)));
  int lanes = 0;
  const int *owners = internal_build_reduction_proxy_plan_wg(team_obj, operation, requested, lanes);
  int local_domain = -1;
  int local_lane = -1;

  for (int domain = 0; domain < view.ipc_domain_count; domain++) {
    if (view.domain_first(domain) == constmem.ipc_first_pe) {
      local_domain = domain;
      for (int lane = 0; lane < lanes; lane++) {
        if (owners[domain * requested + lane] == constmem.my_pe) {
          local_lane = lane;
        }
      }
    }
  }
  if (local_domain < 0) {
    LOGD_ERROR_ABORT("PXN reduction has no local IPC domain");
  }

  const int tid = get_flat_block_id();
  const int block_size = get_flat_block_size();
  const int qp_row = team_obj->pool_index_ % num_qps_per_pe;
  long *p_sync = team_obj->reduce_pSync;
  int64_t epoch = static_cast<int64_t>(team_obj->proxy_reduce_sync_epoch);
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);

  // One protocol for WORLD/partial teams and both reduction outputs:
  // parallel local segments -> fold at root-domain owners -> distribute results.
  // Increasing tile rounds keep in-place scatter stores behind consumed input.
  for (int segment = 0; segment < range.segment_count(team_obj->num_pes); segment++) {
    const size_t finish = range.segment_end(segment);
    const size_t length = finish - range.segment_begin(segment);
    const size_t alignment = max(size_t{1}, size_t{16} / sizeof(T));
    const size_t tile_count =
        min(tile_elements, ((length + lanes - 1) / lanes + alignment - 1) / alignment * alignment);
    for (size_t base = range.segment_begin(segment); base < finish; base += lanes * tile_count) {
      const size_t offset = base + static_cast<size_t>(max(0, local_lane)) * tile_count;
      const int count = local_lane >= 0 && offset < finish ? static_cast<int>(min(tile_count, finish - offset)) : 0;
      if (count > 0 && view.is_world) {
        // Contiguous IPC membership permits the existing vectorized local fold.
        // This changes only memory access, not the segment/exchange protocol.
        internal_fused_ipc_reduce<T, Op>(partial, source + offset, 0, count, constmem.ipc_shm_size,
                                         ipcImpl_.shm_rank, tid, block_size);
      } else if (count > 0) {
        bool first = true;
        for (int rank = 0; rank < team_obj->num_pes; rank++) {
          const int member = team_obj->get_pe_in_world(rank);
          if (member < constmem.ipc_first_pe || member >= proxy::WorldProxyIpcDomainEnd(constmem.ipc_first_pe)) {
            continue;
          }
          T *input = const_cast<T *>(source + offset);
          if (member != constmem.my_pe) {
            int local_slot = -1;
            if (!ipcImpl_.isIpcAvailable(constmem.my_pe, member, &local_slot)) {
              LOGD_ERROR_ABORT("PXN reduction member is not IPC accessible");
            }
            input = reinterpret_cast<T *>(get_local_ptr(source + offset, local_slot));
          }
          for (int i = tid; i < count; i += block_size) {
            T value = uncached_load(input + i);
            if (first) {
              partial[i] = value;
            } else {
              OpWrap<Op>::Calc(&value, partial + i, 0);
            }
          }
          __syncthreads();
          first = false;
        }
      }
      internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch++);

      for (int domain = 1; domain < view.ipc_domain_count; domain++) {
        if (local_domain == domain && count > 0) {
          internal_proxy_putmem_wg(received, partial, static_cast<size_t>(count) * sizeof(T),
                                   owners[local_lane], qp_row, wf_info);
        }
        internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch++);
        if (local_domain == 0 && count > 0) {
          for (int i = tid; i < count; i += block_size) {
            T value = uncached_load(received + i);
            OpWrap<Op>::Calc(&value, partial + i, 0);
          }
          __syncthreads();
        }
        internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch++);
      }
      if (local_domain == 0 && count > 0) {
        for (int domain = 1; domain < view.ipc_domain_count; domain++) {
          internal_proxy_putmem_wg(partial, partial, static_cast<size_t>(count) * sizeof(T),
                                   owners[domain * requested + local_lane], qp_row, wf_info);
        }
      }
      internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch++);

      // Allreduce reads every segment; reduce-scatter reads only its own output.
      for (int lane = 0; lane < lanes; lane++) {
        const size_t lane_begin = base + lane * tile_count;
        const size_t begin = max(lane_begin, wanted_begin);
        const size_t end = min(min(lane_begin + tile_count, finish), wanted_end);
        if (begin < end) {
          internal_proxy_getmem_wg(dest + begin - wanted_begin, partial + begin - lane_begin, (end - begin) * sizeof(T),
                                   owners[local_domain * requested + lane], 0, wf_info);
        }
      }
      internal_proxy_sync_wg(team_obj, p_sync, wf_info, epoch++);
    }
  }

  if (is_thread_zero_in_block()) {
    team_obj->proxy_reduce_sync_epoch = epoch;
    team_obj->proxy_data_route_sequence++;
  }
  __syncthreads();
}

// Wave reductions share one tiled broadcast-and-fold algorithm. Every source
// tile is captured before any in-place output is changed.
template <typename T, ROCSHMEM_OP Op, bool ReduceScatter>
__device__ bool GDAContext::reduce_wave_pxn(rocshmem_team_t team, T *dst, const T *src, int nelems) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  const auto *info = team_obj->tinfo_wrt_world;
  return internal_try_collective_pxn(team_obj, info->pe_start, info->stride, team_obj->num_pes, "reduce_wave",
      [&] __device__() {
        if (proxy::SelectProxyCollectiveLayout(team_obj, info->pe_start, info->stride, team_obj->num_pes) ==
            proxy::ProxyCollectiveLayout::None) {
          return false;
        }

        constexpr size_t capacity = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / (2 * sizeof(T));
        T *stage = static_cast<T *>(team_obj->pWrk);
        T *received = stage + capacity;
        const size_t total = ReduceScatter ? static_cast<size_t>(team_obj->num_pes) * nelems : nelems;
        const size_t wanted_begin = ReduceScatter ? static_cast<size_t>(team_obj->my_pe) * nelems : 0;
        const size_t wanted_end = wanted_begin + nelems;
        ActiveWFInfo wf_info(ctx_id_, ThreadScope::wave);
        int64_t epoch = static_cast<int64_t>(team_obj->proxy_reduce_sync_epoch);
        long *p_sync = team_obj->reduce_pSync;
        if (total == 0) {
          internal_proxy_sync_wave(team_obj, p_sync, wf_info, epoch++);
        }

        for (size_t offset = 0; offset < total; offset += capacity) {
          const size_t count = min(capacity, total - offset);
          memcpy_wave<MemcpyKind::Get>(stage, const_cast<T *>(src + offset), count * sizeof(T));
          internal_proxy_sync_wave(team_obj, p_sync, wf_info, epoch++);
          const size_t begin = max(offset, wanted_begin);
          const size_t end = min(offset + count, wanted_end);
          for (int rank = 0; rank < team_obj->num_pes; rank++) {
            if (!internal_broadcastmem_wave_pxn(team_obj, received, stage, count * sizeof(T),
                                                   team_obj->get_pe_in_world(rank), p_sync, wf_info, epoch)) {
              return false;
            }
            for (size_t i = begin + get_flat_block_id() % WF_SIZE; i < end; i += WF_SIZE) {
              T value = uncached_load(received + i - offset);
              if (rank == 0) {
                dst[i - wanted_begin] = value;
              } else {
                OpWrap<Op>::Calc(&value, dst + i - wanted_begin, 0);
              }
            }
            internal_proxy_sync_wave(team_obj, p_sync, wf_info, epoch++);
          }
        }
        if (is_thread_zero_in_wave()) {
          team_obj->proxy_reduce_sync_epoch = epoch;
        }
        __threadfence_system();
        __builtin_amdgcn_wave_barrier();
        return true;
      });
}

/**
 * @brief Fused IPC-aware vectorized reduction with single write optimization
 *
 * Performs an optimized reduction operation across IPC (Inter-Process Communication)
 * peers within the same node. This function reduces data from all local GPUs
 * (sharing memory via IPC) and writes the final result exactly once to minimize
 * memory bandwidth consumption.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ __noinline__ void GDAContext::internal_fused_ipc_reduce(T *dst, const T *src, int source_offset, int count,
                                                                   int local_size, int local_slot, int wg_id,
                                                                   int wg_size) {
  using VecT = std::conditional_t<
      std::is_same_v<T, float>, float4,
      std::conditional_t<std::is_same_v<T, double>, double2,
                         std::conditional_t<std::is_same_v<T, int>, int4,
                                            std::conditional_t<std::is_same_v<T, unsigned int>, uint4, T>>>>;
  constexpr int vec_width = sizeof(VecT) / sizeof(T);
  constexpr bool vectorizable = !std::is_same_v<VecT, T>;
  bool used_vector_path = false;

  if constexpr (vectorizable) {
    const T *segment_src = src + source_offset;
    const bool aligned = (reinterpret_cast<uintptr_t>(segment_src) % alignof(VecT)) == 0 &&
                         (reinterpret_cast<uintptr_t>(dst) % alignof(VecT)) == 0;
    if (aligned && (source_offset % vec_width) == 0 && (count % vec_width) == 0) {
      const int vectors = count / vec_width;
      for (int i = wg_id; i < vectors; i += wg_size) {
        VecT result = reinterpret_cast<const VecT *>(segment_src)[i];
        T *result_elem = reinterpret_cast<T *>(&result);
        for (int slot = 0; slot < local_size; ++slot) {
          if (slot == local_slot) continue;
          const T *peer_src = reinterpret_cast<const T *>(get_local_ptr(src, slot)) + source_offset;
          VecT value = reinterpret_cast<const VecT *>(peer_src)[i];
          T *value_elem = reinterpret_cast<T *>(&value);
          for (int v = 0; v < vec_width; ++v) {
            OpWrap<Op>::Calc(value_elem + v, result_elem + v, 0);
          }
        }
        reinterpret_cast<VecT *>(dst)[i] = result;
      }
      used_vector_path = true;
    }
  }

  // Scalar fallback path for unaligned or unsupported types
  // Processes one element at a time with correct semantics but lower throughput
  if (!used_vector_path) {
    for (int i = wg_id; i < count; i += wg_size) {
      T result = src[source_offset + i];
      for (int slot = 0; slot < local_size; ++slot) {
        if (slot == local_slot) continue;
        const T *peer_src = reinterpret_cast<const T *>(get_local_ptr(src, slot)) + source_offset;
        OpWrap<Op>::Calc(const_cast<T *>(peer_src + i), &result, 0);
      }
      dst[i] = result;
    }
  }
  __syncthreads();
}

/*
 * Visual representation of the ring_allreduce algorithm below
 * assuming 4 PEs and a single segment.
 *
 *         Initial state
 *  PE#     0              1             2              3
 *        [00]           [10]          [20]           [30]
 *        [01]           [11]          [21]           [31]
 *        [02]           [12]          [22]           [32]
 *        [03]           [13]          [23]           [33]
 *
 * Loop 1:
 *        iter 0
 *  PE#     0              1             2              3
 *        [00+30]        [10]          [20]           [30]
 *        [01]           [01+11]       [21]           [31]
 *        [02]           [12]          [12+22]        [32]
 *        [03]           [13]          [23]           [23+33]
 *
 *        iter 1
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [20]           [30]
 *        [01]           [01+11]       [01+11+21]     [31]
 *        [02]           [12]          [12+22]        [12+22+32]
 *        [03+23+33]     [13]          [23]           [23+33]
 *
 *        iter 2
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [00+10+20+30]  [30]
 *        [01]           [01+11]       [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [12]          [12+22]        [12+22+32]
 *        [03+23+33]     [03+13+23+33] [23]           [23+33]
 *
 * Loop 2:
 *
 *       iter 3
 *  PE#     0              1             2              3
 *        [00+30]        [00+10+30]    [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11]       [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [12+22]        [12+22+32]
 *        [03+23+33]     [03+13+23+33] [03+13+23+33]  [23+33]
 *
 *       iter 4
 *  PE#     0              1             2              3
 *        [00+10+20+30]  [00+10+30]    [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11+21+31] [01+11+21]     [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [02+12+22+32]  [12+22+32]
 *        [03+23+33]     [03+13+23+33] [03+13+23+33]  [03+13+23+33]
 *
 *        iter 5
 *  PE#     0              1             2              3
 *        [00+10+20+30]  [00+10+20+30] [00+10+20+30]  [00+10+20+30]
 *        [01+11+21+31]  [01+11+21+31] [01+11+21+31]  [01+11+21+31]
 *        [02+12+22+32]  [02+12+22+32] [02+12+22+32]  [02+12+22+32]
 *        [03+13+23+33]  [03+13+23+33] [03+13+23+33]  [03+13+23+33]
 */
template <typename T, ROCSHMEM_OP Op>
__device__ void GDAContext::internal_ring_allreduce_das(T *dst, const T *src, int nelems,
                                                        GDATeam *team_obj,  // NOLINT(runtime/int)
                                                        int n_seg, int seg_size, int chunk_size,
                                                        ActiveWFInfo &wf_info) {
  int PE_size = team_obj->tinfo_wrt_world->size;
  long *pSync = team_obj->reduce_pSync;
  T *pWrk = reinterpret_cast<T *>(team_obj->pWrk);
  int my_pe_in_team = team_obj->my_pe;
  long sequence_base = team_obj->reduce_sequence_number;

  int off_seg, off_send, off_recv;
  int send_pe = (my_pe_in_team + 1) % PE_size;
  // send_pe is relative to team, convert it relative to team world
  send_pe = team_obj->get_pe_in_world(send_pe);
  long wait_val;  // NOLINT(runtime/int)

  int wg_size = get_flat_block_size();
  int wg_id = get_flat_block_id();

  for (int i = wg_id; i < nelems; i += wg_size) {
    dst[i] = src[i];
  }
  __syncthreads();

  for (int seg = 0; seg < n_seg; seg++) {
    off_seg = seg * seg_size;
    // Loop 2 in the algorithm above
    for (int iter = 0; iter < PE_size - 1; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      off_recv = (((my_pe_in_team - iter + 2 * PE_size) % PE_size) * chunk_size);

      // Keep the payload and its completion signal on the same RC QP.  RC
      // ordering makes the payload remotely visible before the signal, and
      // avoids quieting every QP in the context at every ring step.
      int qp_index = get_qp_index(send_pe, wf_info);
      internal_putmem_nbi_wg(reinterpret_cast<void *>(&pWrk[off_send]),
                             reinterpret_cast<void *>(&dst[off_send + off_seg]), chunk_size * sizeof(T),
                             send_pe, qp_index, wf_info);

      if (is_thread_zero_in_block()) {
        wait_val = sequence_base + seg + 1;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, qp_index, wf_info);
#if ROCSHMEM_ARCH_HYGON
        __threadfence_system();
#endif  // ROCSHMEM_ARCH_HYGON
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
      __syncthreads();
      gda_compute_reduce<T, Op>(&pWrk[off_recv], &dst[off_seg + off_recv], chunk_size, wg_id, wg_size);
    }

    // Loop 2 in the example above
    for (int iter = PE_size - 1; iter < 2 * PE_size - 2; iter++) {
      off_send = (((my_pe_in_team + 1 - iter + 2 * PE_size) % PE_size) * chunk_size);
      int qp_index = get_qp_index(send_pe, wf_info);
      internal_putmem_nbi_wg(reinterpret_cast<void *>(&dst[off_send + off_seg]),
                             reinterpret_cast<void *>(&dst[off_send + off_seg]), chunk_size * sizeof(T),
                             send_pe, qp_index, wf_info);

      if (is_thread_zero_in_block()) {
        wait_val = sequence_base + seg + 1;
        internal_putmem(&pSync[iter], &wait_val, sizeof(*pSync), send_pe, qp_index, wf_info);
#if ROCSHMEM_ARCH_HYGON
        __threadfence_system();
#endif  // ROCSHMEM_ARCH_HYGON
        wait_until(&pSync[iter], ROCSHMEM_CMP_EQ, wait_val);
      }
      __syncthreads();
    }
  }
  __syncthreads();

  if (is_thread_zero_in_block()) {
    team_obj->reduce_sequence_number += n_seg;
  }
  __syncthreads();
}

template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_wg_das(rocshmem_team_t team, T *dest, const T *source, int nreduce) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);

  int PE_size = team_obj->tinfo_wrt_world->size;

  size_t direct_pWrk = PE_size * nreduce;
  size_t direct_pSync = PE_size;
  size_t ring_pSync = 2 * PE_size;
  size_t provided_pWrk = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE;
  size_t provided_pSync = ROCSHMEM_REDUCE_SYNC_SIZE;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);

  const int pe_start = team_obj->tinfo_wrt_world->pe_start;
  const int stride = team_obj->tinfo_wrt_world->stride;
  if (internal_try_collective_pxn(team_obj, pe_start, stride, PE_size, "allreduce",
      [&] __device__() {
        if (proxy::SelectProxyCollectiveLayout(team_obj, pe_start, stride, PE_size) ==
            proxy::ProxyCollectiveLayout::None) {
          return false;
        }
        internal_try_sync_pxn(team_obj, team_obj->barrier_pSync, ThreadScope::wg);
        return nreduce == 0 || internal_try_reduce_wg_proxy<T, Op>(team_obj, dest, source, nreduce, wf_info);
      })) {
    return ROCSHMEM_SUCCESS;
  }

  // Both NIC policies use the shared proxy dispatcher and completion barrier.
  if (!constmem.pxn_enabled && internal_try_reduce_wg_proxy<T, Op>(team_obj, dest, source, nreduce, wf_info)) {
    return ROCSHMEM_SUCCESS;
  }

  // Messages above DIRECT_MAX use ring. default 8192 (8KB).
  constexpr int DIRECT_MAX_NELEMS = 8192;

  bool use_direct =
      (provided_pWrk >= direct_pWrk) && (provided_pSync >= direct_pSync) && (nreduce <= DIRECT_MAX_NELEMS);
  if (use_direct) {
    internal_direct_allreduce_wg<T, Op>(dest, source, nreduce, team_obj, wf_info);
  } else {
    if (ring_pSync <= ROCSHMEM_REDUCE_SYNC_SIZE) {
      size_t ring_pWrk = provided_pWrk;
      // integer division truncating value
      int chunk_size = ring_pWrk / PE_size;
      int seg_size = chunk_size * PE_size;

      // integer division truncating value
      int n_seg = nreduce / seg_size;
      // integer division rounding up
      int n_seg_up = (nreduce - 1) / seg_size + 1;
      // recalculate chunk_size
      chunk_size = seg_size / PE_size;

      if (n_seg > 0) {
        internal_ring_allreduce_das<T, Op>(dest, source, nreduce, team_obj, n_seg, seg_size, chunk_size, wf_info);
      }
      if (n_seg_up > n_seg) {
        T *p_dst = (dest + (n_seg * seg_size));
        const T *p_src = (source + (n_seg * seg_size));
        int p_count = nreduce - (n_seg * seg_size);
        int p_chunk = p_count / PE_size;

        if (p_chunk > 0) {
          internal_ring_allreduce_das<T, Op>(p_dst, p_src, (p_chunk * PE_size), team_obj, 1, (p_chunk * PE_size),
                                             p_chunk, wf_info);
        }

        if ((p_chunk * PE_size) < p_count) {
          // Final elements need to use direct_allreduce
          p_count -= (p_chunk * PE_size);
          p_dst += (p_chunk * PE_size);
          const T *p_src2 = p_src + (p_chunk * PE_size);

          internal_direct_allreduce_wg<T, Op>(p_dst, p_src2, p_count, team_obj, wf_info);
        }
      }
    } else {
      LOGD_WARN("Unsupported reduction size for GDA conduit.");
      return ROCSHMEM_ERROR;
    }
  }
  barrier_wg(team);
  return ROCSHMEM_SUCCESS;
}

/*
 * Reduce-scatter: PE r receives the element-wise reduction of
 * source[r*nreduce .. (r+1)*nreduce - 1] across all PEs into dest[0..nreduce-1].
 *
 * The operation uses team-owned pWrk and pSync. Concurrent workgroups must
 * use distinct team instances and input/output buffers. All threads in the
 * invoking workgroup must participate in the operation and matching barriers.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_scatter_wg_das(rocshmem_team_t team, T *dest, const T *source, int nreduce,
                                                 int elem_offset, int elem_count) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int PE_size = team_obj->tinfo_wrt_world->size;
  int PE_start = team_obj->tinfo_wrt_world->pe_start;
  int stride = team_obj->tinfo_wrt_world->stride;
  int my_pe = constmem.my_pe;
  int team_rank = (my_pe - PE_start) / stride;

  if (elem_count < 0) elem_count = nreduce;
  if (internal_try_collective_pxn(team_obj, PE_start, stride, PE_size, "reduce-scatter",
      [&] __device__() {
        if (proxy::SelectProxyCollectiveLayout(team_obj, PE_start, stride, PE_size) ==
            proxy::ProxyCollectiveLayout::None) {
          return false;
        }
        // Publish all inputs before a proxy reads another PE's IPC mapping.
        internal_try_sync_pxn(team_obj, team_obj->barrier_pSync, ThreadScope::wg);
        return elem_count == 0 ||
               internal_try_reduce_scatter_wg_proxy<T, Op>(team_obj, dest, source, nreduce, elem_offset, elem_count);
      })) {
    return ROCSHMEM_SUCCESS;
  }

  if (!constmem.pxn_enabled &&
      internal_try_reduce_scatter_wg_proxy<T, Op>(team_obj, dest, source, nreduce, elem_offset, elem_count)) {
    return ROCSHMEM_SUCCESS;
  }

  long *pSync = team_obj->reduce_pSync;
  T *pWrk = reinterpret_cast<T *>(team_obj->pWrk);
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  int wg_id = get_flat_block_id();
  int wg_size = get_flat_block_size();
  int pWrk_elems = static_cast<int>(ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / sizeof(T));
  int chunk_size = max(1, pWrk_elems / PE_size);
  int n_chunks = (elem_count + chunk_size - 1) / chunk_size;
  int64_t flag_val = 1;
  int finish = PE_start + stride * PE_size;

  // pWrk holds one incoming contribution per PE, so process large inputs in chunks.
  for (int c = 0; c < n_chunks; c++) {
    int offset = elem_offset + c * chunk_size;
    int count = min(chunk_size, elem_offset + elem_count - offset);

    // In-place output aliases source block zero. Preserve that contribution
    // in our own scratch slot before seeding the output from another block.
    if (dest == source) {
      for (int j = wg_id; j < count; j += wg_size) {
        pWrk[team_rank * chunk_size + j] = source[offset + j];
      }
      __syncthreads();
    }

    // Seed this PE's output block with its local contribution.
    for (int j = wg_id; j < count; j += wg_size) {
      dest[offset + j] = source[team_rank * nreduce + offset + j];
    }
    __threadfence_system();
    __syncthreads();

    /*
     * Send each remote PE this PE's contribution to that remote PE's output
     * block. The payload and ready flag use the same RC QP, so the receiver
     * cannot observe the flag before the payload is remotely visible.
     */
    for (int pe = PE_start; pe < finish; pe += stride) {
      if (pe != my_pe) {
        int remote_rank = (pe - PE_start) / stride;
        int qp_index = get_qp_index(pe, wf_info);
        const T *contribution = source + remote_rank * nreduce + offset;
        if (dest == source && remote_rank == 0) {
          contribution = pWrk + team_rank * chunk_size;
        }
        internal_putmem_nbi_wg(pWrk + team_rank * chunk_size, contribution, count * sizeof(T), pe, qp_index, wf_info);
        if (is_thread_zero_in_block()) {
          pSync[team_rank] = flag_val;
          __threadfence_system();
          internal_putmem(pSync + team_rank, pSync + team_rank, sizeof(*pSync), pe, qp_index, wf_info);
          pSync[team_rank] = ROCSHMEM_SYNC_VALUE;
        }
      }
    }
    threadfence_system();
    __syncthreads();

    // Wait for every remote contribution, then reduce it into dest.
    for (int pe = PE_start; pe < finish; pe += stride) {
      if (pe != my_pe) {
        int remote_rank = (pe - PE_start) / stride;
        if (is_thread_zero_in_block()) {
          wait_until(&pSync[remote_rank], ROCSHMEM_CMP_EQ, flag_val);
        }
        __syncthreads();
        for (int j = wg_id; j < count; j += wg_size) {
          T value = uncached_load(pWrk + remote_rank * chunk_size + j);
          OpWrap<Op>::Calc(&value, dest + offset + j, 0);
        }
        __syncthreads();
        threadfence_system();
      }
    }
    __syncthreads();

    // Reset synchronization slots before the next chunk reuses them.
    for (int j = wg_id; j < PE_size; j += wg_size) {
      pSync[j] = ROCSHMEM_SYNC_VALUE;
    }
    threadfence_system();
    __syncthreads();

    // Ensure all PEs finish this chunk before pWrk and pSync are reused.
    barrier_wg(team);
  }

  return ROCSHMEM_SUCCESS;
}

namespace reduce_scatter_nopxn {

// Private to hybrid_reduce_scatter_wg_nopxn. No persistent Team fields, host
// allocations, diagnostic switches, or shared collective policy are required.
constexpr size_t kSliceBytes = 128 * 1024;
constexpr size_t kReadSliceBytes = 64 * 1024;
constexpr int kReadWindowSlices = 1;
constexpr size_t kSmallLimit = 1024 * 1024;
constexpr size_t kLargeLimit = 8 * 1024 * 1024;
constexpr size_t kControlBytes = 4096;
// Reserve a separate NIC-written probe region in the legacy scratch layout.
constexpr size_t kLegacyProbeBytes = 128;
constexpr size_t kScratchAlignment = 4096;
constexpr size_t kVectorBytes = 16;
constexpr int kMaxLocalRanks = 8;
constexpr size_t kScratchBytes = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double);
static_assert((kScratchAlignment & (kScratchAlignment - 1)) == 0);
static_assert(kControlBytes % kScratchAlignment == 0);
static_assert(kSliceBytes % kScratchAlignment == 0);
static_assert(kReadSliceBytes % kScratchAlignment == 0);
static_assert(kReadWindowSlices > 0 && kReadWindowSlices <= 2);

template <typename T>
struct alignas(kVectorBytes) Pack {
  static_assert(std::is_arithmetic_v<T> && std::is_trivially_copyable_v<T>,
                "RS requires a trivially copyable arithmetic element type");
  static_assert(sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8,
                "RS supports 2-, 4- and 8-byte elements");
  static_assert(kVectorBytes % sizeof(T) == 0);
  static constexpr int width = kVectorBytes / sizeof(T);
  T value[width];
};

// Call only after checking kVectorBytes alignment. Copy representations into
// live Pack objects instead of dereferencing a Pack pointer into a T array.
template <typename T>
__device__ __forceinline__ Pack<T> load_pack(const T *source) {
  static_assert(sizeof(Pack<T>) == kVectorBytes);
  Pack<T> result;
  __builtin_memcpy(&result, __builtin_assume_aligned(source, kVectorBytes),
                   sizeof(result));
  return result;
}

template <typename T>
__device__ __forceinline__ Pack<T> load_pack_uncached(const T *source) {
  static_assert(sizeof(Pack<T>) == kVectorBytes);
  // uncached_load uses this address as an inline-assembly operand; it does
  // not dereference an __int128_t object through a C++ lvalue.
  return __builtin_bit_cast(Pack<T>, uncached_load(
      reinterpret_cast<__int128_t *>(const_cast<T *>(source))));
}

template <typename T>
__device__ __forceinline__ T load_uncached(const T *source) {
  return uncached_load(const_cast<T *>(source));
}

// put_asm reads its source through a signed integer pointer selected by size.
// Supply an actual object of that type, for both vector and scalar output.
// Publication remains the caller's publish_wg responsibility. The vector
// inline-assembly store also needs to retain its payload registers until the
// instruction has consumed them; a later caller fence is too late for that.
template <typename Value>
__device__ __forceinline__ void store_system(void *destination, const Value &value) {
  static_assert(std::is_trivially_copyable_v<Value>);
  static_assert(sizeof(Value) == 2 || sizeof(Value) == 4 ||
                sizeof(Value) == 8 || sizeof(Value) == kVectorBytes);
  using Bits = std::conditional_t<sizeof(Value) == 2, int16_t,
      std::conditional_t<sizeof(Value) == 4, int32_t,
      std::conditional_t<sizeof(Value) == 8, int64_t, __int128_t>>>;
  Bits bits = __builtin_bit_cast(Bits, value);
#if defined(__gfx936__) || defined(__gfx938__)
  if constexpr (sizeof(Value) == kVectorBytes) {
    // Keep the wait in the same asm statement: the compiler cannot otherwise
    // see the outstanding VMEM use of these input VGPRs. The fixed-width local
    // reduction exposed immediate payload-register reuse after this store.
    asm volatile("flat_store_dwordx4 %0, %1, glc slc\n"
                 "s_waitcnt vmcnt(0)"
                 :
                 : "v"(destination), "v"(bits)
                 : "memory");
    return;
  }
#endif
  put_asm(reinterpret_cast<uint8_t *>(&bits),
          reinterpret_cast<uint8_t *>(destination), sizeof(bits));
}

struct Slots {
  // NIC-written inboxes, separated from GPU-written publication words by
  // 128 bytes, as in the source RS protocol (not a cache-line-size claim).
  enum { ready = 0, credit = 4, read_ready = 9, read_ack = 10,
         vote = 32, decision_source = 33, received_control = 48,
         received_votes = 64, read_flush = 96 };
};
static_assert(sizeof(long) == 8);
static_assert((Slots::received_control + 1) * sizeof(long) <= kControlBytes);
static_assert((Slots::received_votes + 2 * kMaxLocalRanks) * sizeof(long) <= kControlBytes);
static_assert((Slots::read_flush + 1) * sizeof(long) <= kControlBytes);
static_assert(kScratchBytes >= 2 * kControlBytes + 3 * kSmallLimit);

__device__ __forceinline__ void store(long *address, long value) {
  __hip_atomic_store(address, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool heap_range(const void *ptr, size_t bytes) {
  const uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - constmem.heap_base;
  return offset < constmem.heap_size && bytes <= constmem.heap_size - offset;
}

// Called by every WG lane. A leader-only fence cannot publish other lanes'
// input or output stores, nor acquire the payload for their subsequent loads.
template <typename Ops>
__device__ __forceinline__ void publish_wg(const Ops &ops) {
  ops.fence();
  __syncthreads();
}

__device__ __forceinline__ void acquire_wg() {
  __syncthreads();
  detail::atomic::threadfence<detail::atomic::memory_scope_system,
                             detail::atomic::memory_order_acquire>();
}

template <typename T>
struct State {
  long *control;
  T *tx;
  T *rx;
  T *partial;
  const T *inputs[kMaxLocalRanks];
  int local_size;
  int team_rank;
  int peer_team_rank;
  int peer_world_rank;
  int nreduce;
  int offset;
  int count;
};

struct ScratchLayout {
  uintptr_t control_address;
  size_t bank_bytes;
  size_t required_bytes;
};

// Compute even for a rejecting PE: bootstrap words must have the same heap
// offset on every rank. Physical alignment/capacity are voted on by try_wg.
// Precondition: bytes <= kLargeLimit and pWrk belongs to a valid team.
__device__ __forceinline__ ScratchLayout make_scratch_layout(
    const void *scratch, size_t bytes, bool small) {
  const uintptr_t raw = reinterpret_cast<uintptr_t>(scratch);
  const size_t mask = kScratchAlignment - 1;
  const size_t padding = (kScratchAlignment - ((raw - constmem.heap_base) & mask)) & mask;
  const size_t bank_bytes = small ? max(kSliceBytes, (bytes + mask) & ~mask) : kSliceBytes;
  return {raw + padding, bank_bytes, padding + kControlBytes + 3 * bank_bytes};
}

// Construct IPC input mappings only after all ranks accept the fast path.
template <typename T, typename Ops>
__device__ __forceinline__ State<T> make_state(
    const ScratchLayout &layout, const T *source, int nreduce, int offset,
    int count, int first, int rank, int local, int slot, const Ops &ops) {
  State<T> s{};
  s.control = reinterpret_cast<long *>(layout.control_address);
  s.tx = reinterpret_cast<T *>(layout.control_address + kControlBytes);
  s.rx = reinterpret_cast<T *>(layout.control_address + kControlBytes + layout.bank_bytes);
  s.partial = reinterpret_cast<T *>(layout.control_address + kControlBytes + 2 * layout.bank_bytes);
  s.inputs[0] = source;
  for (int p = 0, index = 1; p < local; ++p) {
    if (p != slot) {
      s.inputs[index++] = reinterpret_cast<const T *>(ops.local_ptr(source, p));
    }
  }
  s.local_size = local;
  s.team_rank = rank;
  s.peer_team_rank = (1 - rank / local) * local + slot;
  s.peer_world_rank = first + s.peer_team_rank;
  s.nreduce = nreduce;
  s.offset = offset;
  s.count = count;
  return s;
}

// RS-only leaf: retain the source's 16-byte vector body, scalar tail,
// uncached NIC payload reads and system-scope output stores. IPC mappings are
// prepared once per invocation, rather than looked up in the element loop.
template <typename T, ROCSHMEM_OP Op, int LocalRanks>
__device__ __forceinline__ void reduce_slice_impl(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  static_assert(LocalRanks == 0 || (LocalRanks > 1 && LocalRanks <= kMaxLocalRanks));
  const int local = LocalRanks ? LocalRanks : s.local_size;
  constexpr int width = Pack<T>::width;
  const int tid = get_flat_block_id(), threads = get_flat_block_size();
  const T *inputs[kMaxLocalRanks];
  bool aligned = (reinterpret_cast<uintptr_t>(dest) % kVectorBytes) == 0 &&
                 (!received || (reinterpret_cast<uintptr_t>(received) % kVectorBytes) == 0);
  for (int p = 0; p < local; ++p) {
    inputs[p] = s.inputs[p] + offset;
    aligned = aligned && (reinterpret_cast<uintptr_t>(inputs[p]) % kVectorBytes) == 0;
  }
  const int vectors = aligned ? count / width : 0;
  for (int i = tid; i < vectors; i += threads) {
    Pack<T> result = load_pack(inputs[0] + i * width);
    for (int p = 1; p < local; ++p) {
      Pack<T> value = load_pack(inputs[p] + i * width);
      #pragma unroll
      for (int v = 0; v < width; ++v)
        OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    }
    if (received) {
      Pack<T> value = load_pack_uncached(received + i * width);
      #pragma unroll
      for (int v = 0; v < width; ++v)
        OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    }
    store_system(dest + i * width, result);
  }
  for (int i = vectors * width + tid; i < count; i += threads) {
    T result = inputs[0][i];
    for (int p = 1; p < local; ++p) {
      T value = inputs[p][i];
      OpWrap<Op>::Calc(&value, &result, 0);
    }
    if (received) {
      T value = load_uncached(received + i);
      OpWrap<Op>::Calc(&value, &result, 0);
    }
    store_system(dest + i, result);
  }
}

template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_slice(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  reduce_slice_impl<T, Op, 0>(dest, s, offset, count, received);
}

// Specialize the existing IPC topology, not a test size. Constant input indices
// let the compiler keep the eight mappings in registers through each slice.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_pipeline_slice(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  if (s.local_size == kMaxLocalRanks)
    reduce_slice_impl<T, Op, kMaxLocalRanks>(dest, s, offset, count, received);
  else
    reduce_slice_impl<T, Op, 0>(dest, s, offset, count, received);
}

// Merge a staged local partial with the received contribution. Used by both
// the overlapped READ path and the general inter-node ring.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void merge_staged(
    T *output, const T *staged, const T *received, int count) {
  constexpr int width = Pack<T>::width;
  const int tid = get_flat_block_id(), threads = get_flat_block_size();
  const bool aligned = ((reinterpret_cast<uintptr_t>(staged) |
                         reinterpret_cast<uintptr_t>(received) |
                         reinterpret_cast<uintptr_t>(output)) % kVectorBytes) == 0;
  const int vectors = aligned ? count / width : 0;
  for (int i = tid; i < vectors; i += threads) {
    Pack<T> result = load_pack_uncached(staged + i * width);
    Pack<T> value = load_pack_uncached(received + i * width);
    #pragma unroll
    for (int v = 0; v < width; ++v)
      OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    store_system(output + i * width, result);
  }
  for (int i = vectors * width + tid; i < count; i += threads) {
    T result = load_uncached(staged + i);
    T value = load_uncached(received + i);
    OpWrap<Op>::Calc(&value, &result, 0);
    store_system(output + i, result);
  }
}

struct AdmissionTree {
  int parent;
  int child_begin;
  int child_end;
};

// Two rank groups limit the control path to two edges. For two equally sized
// IPC domains only their leaders communicate across domains, without relying
// on the topology currently being voted on. Odd team sizes can reject safely.
// try_wg restricts this bootstrap to teams of 4..16 ranks.
__device__ __forceinline__ AdmissionTree admission_tree(int rank, int ranks) {
  const int split = (ranks + 1) / 2;
  if (rank == 0) return {-1, 1, split + 1};
  if (rank == split) return {0, split + 1, ranks};
  return {rank < split ? 0 : split, 0, 0};
}

// WG leader only. Each child sends once into its own inbox index; zero means
// not yet arrived. Negative votes or differing modes reject the whole team.
template <typename Ops>
__device__ __forceinline__ long gather_admission_votes(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  long decision = vote;
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  for (int child = tree.child_begin; child < tree.child_end; ++child) {
    ops.wait_nonzero(control + Slots::received_votes + child);
    ops.hdp(team->get_pe_in_world(child));
    detail::atomic::threadfence<detail::atomic::memory_scope_system,
                               detail::atomic::memory_order_acquire>();
    if (uncached_load(control + Slots::received_votes + child) != decision)
      decision = -1;
  }
  return decision;
}

// WG leader only. Vote and decision use distinct immutable source words:
// an ancestor may deliver the decision while the upward PUT is still pending.
// Neither word can be reused before the rejection join or final payload join.
template <typename Ops>
__device__ __forceinline__ void exchange_admission_decision(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  long decision = gather_admission_votes(team, control, vote, ops);
  if (team->my_pe != 0) {
    const int peer = team->get_pe_in_world(tree.parent);
    // No transfer has used this rank's vote word before its subtree is ready.
    store(control + Slots::vote, decision);
    ops.fence();
    ops.put_nbi(control + Slots::received_votes + team->my_pe,
                control + Slots::vote, sizeof(long), peer);
    ops.wait_nonzero(control + Slots::received_control);
    ops.hdp(peer);
    detail::atomic::threadfence<detail::atomic::memory_scope_system,
                               detail::atomic::memory_order_acquire>();
    decision = uncached_load(control + Slots::received_control);
  }
  store(control + Slots::decision_source, decision);
  ops.fence();
  for (int child = tree.child_begin; child < tree.child_end; ++child)
    ops.put_nbi(control + Slots::received_control,
                control + Slots::decision_source, sizeof(long),
                team->get_pe_in_world(child));
}

// All team WGs enter this bootstrap, including a PE whose local admission
// failed. Only existing symmetric scratch and the team barrier are needed.
template <typename Ops>
__device__ __forceinline__ bool admit_wg(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  ops.join();  // Previous users of this team's pWrk have all left.
  for (int i = get_flat_block_id(); static_cast<size_t>(i) < kControlBytes / sizeof(long);
       i += get_flat_block_size())
    store(control + i, 0);
  __syncthreads();
  if (is_thread_zero_in_block()) store(control + Slots::vote, vote);
  publish_wg(ops);
  ops.join();  // Every inbox is initialized and all input writers have joined.
  if (is_thread_zero_in_block())
    exchange_admission_decision(team, control, vote, ops);
  acquire_wg();
  const bool accepted = uncached_load(control + Slots::decision_source) > 0;
  __syncthreads();
  // A fallback may reuse scratch immediately; finish all control traffic first.
  // Accepted work retains these words until try_wg's final team join.
  if (!accepted) ops.join();
  return accepted;
}

// Every lane participates. The outgoing full TX bank stays immutable until
// the invocation ACK; windows bound only this WG's outstanding READ payload.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_read_window_wg(
    T *dest, const State<T> &s, int processed, int count, const Ops &ops) {
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  if (is_thread_zero_in_block()) {
    for (size_t off = 0; off < bytes; off += kReadSliceBytes)
      ops.read_nbi(reinterpret_cast<char *>(s.rx + processed) + off,
                    reinterpret_cast<char *>(s.tx + processed) + off,
                    min(kReadSliceBytes, bytes - off), s.peer_world_rank);
  }
  __syncthreads();
  // Overlap this window's READ with its local partial in the third bank.
  reduce_slice<T, Op>(s.partial + processed, s,
      static_cast<size_t>(s.team_rank) * s.nreduce + s.offset + processed,
      count, nullptr);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.drain(s.peer_world_rank);
    // CQ completion alone did not make incoming READ bytes stable to the GPU
    // in wire-witness tests. Read the local RX back through the same NIC's
    // self QP before consuming it; the probe result itself is not consumed.
    ops.flush_read_visibility(s.control + Slots::read_flush, s.rx + processed,
                              min(bytes, sizeof(long)));
    ops.hdp(s.peer_world_rank);
  }
  acquire_wg();
  merge_staged<T, Op>(dest + s.offset + processed, s.partial + processed,
                      s.rx + processed, count);
}

template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_wg(T *dest, const State<T> &s, const Ops &ops) {
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  reduce_slice<T, Op>(s.tx, s, static_cast<size_t>(s.peer_team_rank) * s.nreduce + s.offset,
                      s.count, nullptr);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.add(s.control + Slots::read_ready, 1, s.peer_world_rank);
    ops.wait(s.control + Slots::read_ready, 1);
  }
  constexpr int window = static_cast<int>(kReadSliceBytes / sizeof(T)) * kReadWindowSlices;
  for (int processed = 0; processed < s.count; processed += window)
    small_read_window_wg<T, Op>(dest, s, processed,
                                min(window, s.count - processed), ops);
  // Windows use disjoint RX/partial ranges. Publish every lane before ACK;
  // try_wg's final team join keeps local inputs alive until all readers finish.
  // The peer ACK below additionally completes the full TX bank's READ lifetime.
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.add(s.control + Slots::read_ack, 1, s.peer_world_rank);
    ops.wait(s.control + Slots::read_ack, 1);
    ops.drain(s.peer_world_rank);
  }
  acquire_wg();
}

// Two-domain, depth-one pipeline using one payload QP per peer.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void pipeline_wg(T *dest, const State<T> &s, const Ops &ops) {
  const int slice = static_cast<int>(kSliceBytes / sizeof(T));
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  long last_sent = 0;
  for (int processed = 0; processed < s.count; processed += slice) {
    const int count = min(slice, s.count - processed);
    const int offset = s.offset + processed;
    const long epoch = last_sent + 1;
    if (is_thread_zero_in_block() && last_sent) ops.wait(s.control + Slots::credit, last_sent);
    __syncthreads();
    reduce_pipeline_slice<T, Op>(s.tx, s, static_cast<size_t>(s.peer_team_rank) * s.nreduce + offset,
                        count, nullptr);
    publish_wg(ops);
    // The previous payload PUT and probe completed within their iteration;
    // credit above grants reuse of the peer RX slot. Remaining control AMOs
    // have no TX source buffer, so no extra pre-post drain is required.
    // publish_wg above already joined every lane's new TX stores.
    ops.write_nbi_wg(s.rx, s.tx, static_cast<size_t>(count) * sizeof(T), s.peer_world_rank);
    publish_wg(ops);
    if (is_thread_zero_in_block()) {
      ops.drain(s.peer_world_rank);
      // A completed PUT alone did not suffice in the source wire-witness
      // checks. Keep the read-after-write PCIe flush probe before ready.
      ops.read_nbi(s.partial, s.rx, sizeof(long), s.peer_world_rank);
      ops.drain(s.peer_world_rank);
      ops.add(s.control + Slots::ready, 1, s.peer_world_rank);
      ops.wait(s.control + Slots::ready, epoch);
      ops.hdp(s.peer_world_rank);
    }
    acquire_wg();
    reduce_pipeline_slice<T, Op>(dest + offset, s,
        static_cast<size_t>(s.team_rank) * s.nreduce + offset, count, s.rx);
    publish_wg(ops);
    // All RX readers have joined before the peer can refill this slot. Atomic
    // Delta-one credit acknowledges the epoch without a stack-backed PUT.
    if (is_thread_zero_in_block()) ops.add(s.control + Slots::credit, 1, s.peer_world_rank);
    __syncthreads();
    last_sent = epoch;
  }
  if (is_thread_zero_in_block()) {
    ops.wait(s.control + Slots::credit, last_sent);
    ops.drain(s.peer_world_rank);
  }
  // All payload/credit operations have completed. The enclosing final team
  // join also joins local input readers before the caller may reuse its input.
  publish_wg(ops);
}

template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ bool try_wg(
    GDATeam *team, T *dest, const T *source, int nreduce, int offset, int count,
    int first, int stride, int ranks, int rank, const Ops &ops) {
  // Only team-uniform API/range properties can reject before the vote. The
  // caller has already selected a valid non-PXN hierarchical team/context.
  if (count <= 0 || nreduce <= 0 || offset < 0 || offset > nreduce || count > nreduce - offset ||
      ranks < 4 || ranks > 2 * kMaxLocalRanks || stride != 1) return false;
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  if (bytes > kLargeLimit) return false;
  const bool small = bytes < kSmallLimit;
  const int local = constmem.ipc_shm_size;
  const int slot = ops.local_slot();
  bool supported = constmem.gda_provider == GDAProvider::MLX5 &&
      local > 1 && local <= kMaxLocalRanks && ranks == 2 * local && slot >= 0 && slot < local &&
      constmem.ipc_stride == 1 && first % local == 0 && rank >= 0 && rank < ranks &&
      rank % local == slot && constmem.ipc_first_pe == first + (rank / local) * local;
#if !(defined(__gfx936__) || defined(__gfx938__))
  supported = supported && small;
#endif
  // get_local_ptr maps the IPC heap, not arbitrary externally registered
  // user buffers. Validate complete blocks before constructing any mappings.
  const size_t block_bytes = static_cast<size_t>(nreduce) * sizeof(T);
  const bool size_ok = block_bytes <= SIZE_MAX / static_cast<size_t>(ranks);
  const size_t source_bytes = size_ok ? block_bytes * static_cast<size_t>(ranks) : 0;
  const uintptr_t da = reinterpret_cast<uintptr_t>(dest), sa = reinterpret_cast<uintptr_t>(source);
  supported = supported && size_ok && heap_range(source, source_bytes) && heap_range(dest, block_bytes) &&
      (da <= sa ? block_bytes <= sa - da : source_bytes <= da - sa);

  const ScratchLayout layout = make_scratch_layout(team->pWrk, bytes, small);
  supported = supported && heap_range(team->pWrk, kScratchBytes) &&
      (constmem.heap_base & (kScratchAlignment - 1)) == 0 &&
      layout.required_bytes <= kScratchBytes;
  if (supported) {
    for (int p = 0; p < local; ++p)
      supported = ops.mapped_slot(constmem.ipc_first_pe + p) == p && supported;
  }
  long *control = reinterpret_cast<long *>(layout.control_address);
  // Encode the chosen mode and IPC width, so mismatching local topology or
  // capability cannot put peers on different protocols. Negative votes reject.
  const long vote = supported ? local + (small ? 16 : 32) : -1;
  if (!admit_wg(team, control, vote, ops)) return false;

  const State<T> s = make_state<T>(layout, source, nreduce, offset, count,
                                  first, rank, local, slot, ops);
  if (small) small_wg<T, Op>(dest, s, ops);
  else pipeline_wg<T, Op>(dest, s, ops);
  publish_wg(ops);
  // No state persists in pWrk. Drain/ACK/join before another collective or
  // the next invocation is allowed to overwrite either payload or control.
  ops.join();
  return true;
}

}  // namespace reduce_scatter_nopxn

/*
 * Hierarchical reduce-scatter for teams spanning multiple IPC domains.
 * The private two-domain fast path below uses READ64/overlap or a 128 KiB
 * depth-one pipeline. The original general ring remains the fallback:
 * Each local slot first reduces matching source blocks from its IPC peers
 * into pWrk, then matching slots exchange and reduce those partial blocks
 * through a ring connecting IPC domains. Each ring transfer uses one QP and at most
 * 64 KiB of payload.
 *
 * The caller must provide a contiguous team composed of equally sized
 * IPC domains. Concurrent workgroups must use distinct team-owned pWrk/pSync and
 * non-overlapping output ranges. Source blocks retain their full nreduce
 * stride; each workgroup processes only its assigned element range.
 * All threads in the workgroup must participate.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ __noinline__ int GDAContext::hybrid_reduce_scatter_wg_nopxn(
    GDATeam *team_obj, T *dest, const T *source, int nreduce,
    int elem_offset, int elem_count, int PE_start, int stride, int PE_size,
    int team_rank) {

  // Keep access to private context methods in member scope, like the existing
  // broadcast/fcollect adapters. Only this RS entry instantiates the helpers.
  ActiveWFInfo rs_wf(ctx_id_, ThreadScope::wg);
  // Execution contract:
  // - join() and write_nbi_wg(): every lane in the invoking WG participates.
  // - wait/wait_nonzero/drain/hdp/put_nbi/read_nbi/add: WG leader only.
  // - flush_read_visibility/flush_legacy_put_visibility: WG leader only.
  // - fence(): orders the calling lane's stores; publish_wg calls it on all lanes.
  // - All transfer addresses are LOCAL symmetric addresses, relocated once by
  //   the transport. local_ptr instead returns an IPC-mapped GPU address.
  struct NativeOps {
    GDAContext &ctx;
    GDATeam *team;
    ActiveWFInfo &wf;
    __device__ __forceinline__ int local_slot() const { return ctx.ipcImpl_.shm_rank; }
    __device__ __forceinline__ int mapped_slot(int pe) const {
      int slot = -1;
      return ctx.ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &slot) ? slot : -1;
    }
    __device__ __forceinline__ char *local_ptr(const void *address, int slot) const {
      return ctx.get_local_ptr(address, slot);
    }
    __device__ __forceinline__ int qp(int pe) const { return ctx.get_team_qp_index(team, pe); }
    __device__ __forceinline__ void fence() const { ctx.threadfence_system(); }
    // Team rendezvous plus completion of ALL QPs in this context, including
    // traffic from other teams sharing it; this is not a peer-only drain.
    __device__ __forceinline__ void join() const {
      __syncthreads();
      ctx.threadfence_system();
      __syncthreads();
      ctx.barrier_wg(reinterpret_cast<rocshmem_team_t>(team));
    }
    __device__ __forceinline__ void wait(long *word, long epoch) const {
      ctx.wait_until(word, ROCSHMEM_CMP_EQ, epoch);
    }
    __device__ __forceinline__ void wait_nonzero(long *word) const {
      ctx.wait_until(word, ROCSHMEM_CMP_NE, 0L);
    }
    __device__ __forceinline__ void drain(int pe) const { ctx.qps[qp(pe)].quiet(wf); }
    // Leader only. Bypass the IPC copy path deliberately: a NIC read of the
    // receiving GPU is the ordering operation. The same team QP slot selects
    // the same NIC for the remote peer and self. Scratch stays valid through
    // the operation; no new QP, registration or persistent state is needed.
    __device__ __forceinline__ void flush_read_visibility(
        void *probe, const void *received, size_t bytes) const {
      auto &q = ctx.qps[qp(constmem.my_pe)];
      q.get_nbi(probe, received, bytes, wf);
      q.quiet(wf);
    }

    // Leader only, after all WG lanes submitted the legacy payload. Preserve
    // that path's original QP selection, then read back through the same QP
    // before publishing ready. The probe has independent registered storage.
    __device__ __forceinline__ void flush_legacy_put_visibility(
        void *probe, const void *received, size_t bytes, int qp_index) const {
      // get_qp_index advances a round-robin counter: reuse the submitted
      // payload's index, never select a new QP for the completion probe.
      auto &q = ctx.qps[qp_index];
      q.quiet(wf);
      q.get_nbi(probe, received, bytes, wf);
      q.quiet(wf);
    }

    // Flush the receiving GPU's HDP when available. Does not wait for RDMA;
    // callers must establish completion/readiness before hdp and acquire_wg.
    __device__ __forceinline__ void hdp(int pe) const {
      if (mapped_slot(pe) >= 0) return;
      uint32_t *reg = ctx.qps[qp(pe)].gpuHdpReg;
      if (reg) __hip_atomic_store(reg, uint32_t{1}, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ __forceinline__ void put_nbi(void *dst, const void *src, size_t bytes, int pe) const {
      ctx.internal_putmem_nbi(dst, src, bytes, pe, qp(pe), wf);
    }
    __device__ __forceinline__ void read_nbi(void *dst, const void *src, size_t bytes, int pe) const {
      // This overload translates src itself; do not pass get_remote_ptr(src).
      ctx.qps[qp(pe)].get_nbi(dst, src, bytes, wf);
    }
    // Nonblocking payload submission: drain plus protocol ACK/credit govern
    // completion and buffer reuse. All WG lanes must call this adapter.
    __device__ __forceinline__ void write_nbi_wg(void *dst, const void *src, size_t bytes, int pe) const {
      ctx.internal_putmem_nbi_wg(dst, src, bytes, pe, qp(pe), wf);
    }
    __device__ __forceinline__ void add(long *word, long delta, int pe) const {
      auto &q = ctx.qps[qp(pe)];
      auto [address, key] = q.get_raddr_info(word);
      q.atomic_add(reinterpret_cast<void *>(address), key, delta, wf);
    }
  } ops{*this, team_obj, rs_wf};
  // QP count is a context construction invariant. Check before the team's
  // modulo-based QP selection; zero cannot enter the private bootstrap.
  if (!constmem.pxn_enabled && num_qps_per_pe != 0 &&
      reduce_scatter_nopxn::try_wg<T, Op>(team_obj, dest, source, nreduce,
          elem_offset, elem_count, PE_start, stride, PE_size, team_rank, ops))
    return ROCSHMEM_SUCCESS;

  const int local_size = constmem.ipc_shm_size;
  const int local_slot = ipcImpl_.shm_rank;
  const int node_id = team_rank / local_size;
  const int num_nodes = PE_size / local_size;

  T *p_wrk = reinterpret_cast<T *>(team_obj->pWrk);
  long *p_sync = team_obj->reduce_pSync;
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  const int tid = get_flat_block_id();
  const int wg_size = get_flat_block_size();
  constexpr size_t scratch_bytes = reduce_scatter_nopxn::kScratchBytes;
  constexpr size_t probe_bytes = reduce_scatter_nopxn::kLegacyProbeBytes;
  static_assert(probe_bytes >= sizeof(long) && scratch_bytes > probe_bytes);
  static_assert(probe_bytes % sizeof(T) == 0);
  void *probe = reinterpret_cast<char *>(p_wrk) + scratch_bytes - probe_bytes;
  const int scratch_elems = static_cast<int>((scratch_bytes - probe_bytes) / sizeof(T));
  const int scratch_chunk_size = max(1, scratch_elems / num_nodes);
  const int chunk_size = collective_chunk_elems<T>(scratch_chunk_size,
                                                  kReduceScatterChunks);
  rocshmem_team_t team = reinterpret_cast<rocshmem_team_t>(team_obj);

  const int left_node = (node_id - 1 + num_nodes) % num_nodes;
  const int right_node = (node_id + 1) % num_nodes;
  const int right_pe = PE_start + (right_node * local_size + local_slot) * stride;
  const int left_pe = PE_start + (left_node * local_size + local_slot) * stride;

  // Iterate relative to the assigned range, keeping source PE-block strides
  // and destination offsets in the original collective's coordinates.
  for (int processed = 0; processed < elem_count;) {
    const int offset = elem_offset + processed;
    const int count = min(chunk_size, elem_count - processed);

    // Stage 1: slot s reduces, through IPC, one output block per node.  The
    // num_nodes partial blocks form this slot's input to the node-level ring.
    for (int target_node = 0; target_node < num_nodes; ++target_node) {
      const int target_rank = target_node * local_size + local_slot;
      T *partial = p_wrk + target_node * chunk_size;
      const int source_offset = target_rank * nreduce + offset;
      internal_fused_ipc_reduce<T, Op>(partial, source, source_offset, count, local_size, local_slot, tid, wg_size);
    }

    // Finish all IPC input readers before any rank writes dest. In-place
    // output aliases source block zero; a fast local slot can otherwise
    // overwrite input still needed by slot zero, especially in short tails.
    // Every rank joins, including non-aliasing ranks: aliasing is a local
    // buffer property and must not select a collective barrier conditionally.
    ops.join();

    // Stage 2: run the inter-node ring between matching local slots.
    for (int step = 0; step < num_nodes - 1; ++step) {
      const int send_idx = (node_id - step - 1 + num_nodes) % num_nodes;
      const int recv_idx = (node_id - step - 2 + num_nodes) % num_nodes;
      const size_t send_bytes = static_cast<size_t>(count) * sizeof(T);
      // Only the WG leader submits NIC work. get_qp_index increments a
      // non-atomic counter; other waves must not race on that counter.
      // internal_putmem_nbi_wg ignores qp_index on non-leader lanes.
      const int signal_qp = is_thread_zero_in_block()
                                ? get_qp_index(right_pe, wf_info) : 0;

      internal_putmem_nbi_wg(dest + offset,
                             p_wrk + send_idx * chunk_size, send_bytes,
                             right_pe, signal_qp, wf_info);
      __syncthreads();
      if (is_thread_zero_in_block()) {
        // Match the fast pipeline's PUT completion/visibility protocol.
        // The receiver cannot consume payload until this probe has completed.
        ops.flush_legacy_put_visibility(probe, dest + offset,
                                       min(send_bytes, sizeof(long)), signal_qp);
        // The payload and ready signal use the same QP.
        // Use registered team storage for the ready signal.
        p_sync[node_id] = 1;
        __threadfence_system();
        internal_putmem(p_sync + node_id, p_sync + node_id, sizeof(*p_sync), right_pe, signal_qp, wf_info);
        p_sync[node_id] = ROCSHMEM_SYNC_VALUE;
        wait_until(p_sync + left_node, ROCSHMEM_CMP_EQ, 1L);
        ops.hdp(left_pe);
      }
      reduce_scatter_nopxn::acquire_wg();

      // Use the RS-private uncached receive loads and completed system stores,
      // also when ordinary output memory served as the NIC receive buffer.
      T *partial = p_wrk + recv_idx * chunk_size;
      reduce_scatter_nopxn::merge_staged<T, Op>(partial, partial, dest + offset, count);
      reduce_scatter_nopxn::publish_wg(ops);

      // The last ring step produces this node's final block; publish it before the existing team barrier.
      if (step == num_nodes - 2) {
        for (int i = tid; i < count; i += wg_size) {
          dest[offset + i] = p_wrk[node_id * chunk_size + i];
        }
      }
      if (is_thread_zero_in_block()) {
        p_sync[left_node] = ROCSHMEM_SYNC_VALUE;
      }
      threadfence_system();
      __syncthreads();
      barrier_wg(team);
    }
    processed += count;
  }

  return ROCSHMEM_SUCCESS;
}

}  // namespace rocshmem

#endif  // USE_DAS
