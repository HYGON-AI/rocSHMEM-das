// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "reduce_scatter_internal.hpp"

#if defined(USE_DAS)

namespace rocshmem {
namespace reduce_scatter_nopxn {
// All lanes participate. Each QP belongs to exactly one lane; completion
// still covers the entire context, including QPs used by other teams.
// IPC completion follows every QP, and every lane joins before rendezvous.
// The adapter enables this only for transports supporting distinct-QP polls.
template <typename Ops>
__device__ __forceinline__ void complete_context_wg(
    size_t num_qps, int thread, int threads, const Ops &ops) {
  for (size_t qp = static_cast<size_t>(thread); qp < num_qps;
       qp += static_cast<size_t>(threads))
    ops.complete_qp(qp);
  __syncthreads();
  if (thread == 0) ops.complete_ipc();
  __syncthreads();
}

struct AdmissionTree {
  int parent;
  int child_begin;
  int local_children;
  int leader_begin;
  int leader_children;

  __device__ __forceinline__ int count() const {
    return local_children + leader_children;
  }
  __device__ __forceinline__ int child(int index) const {
    return index < local_children ? child_begin + index
        : leader_begin + 8 * (index - local_children);
  }
};

// Groups of at most eight contiguous ranks feed a binary tree of group leaders.
// This bootstrap uses no IPC topology that is still being voted on.
__device__ __forceinline__ AdmissionTree admission_tree(int rank, int ranks) {
  const int group = rank / 8;
  if (rank % 8) return {group * 8, 0, 0, 0, 0};
  const int groups = (ranks + 7) / 8;
  return {group ? ((group - 1) / 2) * 8 : -1, rank + 1,
          min(7, ranks - rank - 1), (2 * group + 1) * 8,
          max(0, min(2, groups - (2 * group + 1)))};
}

// Reuse the bounded-fanout admission tree for every team rendezvous. Each
// parent's arrival slots are cleared BEFORE its children are released. The
// root never writes slot zero: a released peer may already be incrementing
// it in a subsequent public atomic barrier. All WG lanes participate after
// context completion and input publication; no IPC topology is assumed.
template <typename Ops>
__device__ __forceinline__ void rendezvous_wg(
    GDATeam *team, int wave, int waves, bool wave_leader, const Ops &ops) {
  long *sync = team->barrier_pSync;
  const long flag = 1;
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  if (wave_leader) {
    for (int index = wave; index < tree.count(); index += waves) {
      long *arrival = sync + tree.child(index);
      ops.wait(arrival, flag);
      store(arrival, ROCSHMEM_SYNC_VALUE);
    }
  }
  __syncthreads();
  if (tree.parent >= 0 && is_thread_zero_in_block()) {
    ops.join_signal(sync + team->my_pe, &flag,
                    team->get_pe_in_world(tree.parent));
    ops.wait(sync, flag);
    store(sync, ROCSHMEM_SYNC_VALUE);
  }
  __syncthreads();
  for (int index = wave; index < tree.count(); index += waves)
    ops.join_signal_wave(sync, &flag, team->get_pe_in_world(tree.child(index)));
  if (wave_leader) {
    for (int index = wave; index < tree.count(); index += waves)
      ops.join_drain(team->get_pe_in_world(tree.child(index)));
  }
  ops.fence();
  __syncthreads();
}

// WG leader only. Each child sends once into its own inbox index; zero means
// not yet arrived. Negative votes or differing modes reject the whole team.
template <typename Ops>
__device__ __forceinline__ long gather_admission_votes(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  long decision = vote;
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  for (int index = 0; index < tree.count(); ++index) {
    const int child = tree.child(index);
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
  for (int index = 0; index < tree.count(); ++index)
    ops.put_nbi(control + Slots::received_control,
                control + Slots::decision_source, sizeof(long),
                team->get_pe_in_world(tree.child(index)));
}

// All team WGs enter this bootstrap, including a PE whose local admission
// failed. Only existing symmetric scratch and the team barrier are needed.
template <typename Ops>
__device__ __forceinline__ bool admit_wg(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  ops.join();  // Previous users of this team's pWrk have all left.
  for (int i = get_flat_block_id(); static_cast<size_t>(i) < control_bytes(team->num_pes) / sizeof(long);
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

// Separate peer-indexed arrays prevent a faster, different peer from advancing
// a counter past the value currently being awaited. READ visits each peer once;
// the ring advances one monotonic sequence per neighbor across all tiles/steps.
template <typename T>
__device__ __forceinline__ long *ready_word(const State<T> &s, int rank) {
  return s.control + Slots::received_votes + s.rank_words + rank;
}

template <typename T>
__device__ __forceinline__ long *credit_word(const State<T> &s, int rank) {
  return s.control + Slots::received_votes + 2 * s.rank_words + rank;
}

// Every lane participates. Only the first round computes this rank's local
// contribution while READ is outstanding; later rounds accumulate in place.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_read_window_wg(
    T *dest, const State<T> &s, int processed, int count, int peer,
    bool first_round, bool last_round, const Ops &ops) {
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  if (is_thread_zero_in_block()) {
    for (size_t off = 0; off < bytes; off += kReadSliceBytes)
      ops.read_nbi(reinterpret_cast<char *>(s.rx + processed) + off,
                    reinterpret_cast<char *>(s.tx + processed) + off,
                    min(kReadSliceBytes, bytes - off), peer);
  }
  __syncthreads();
  // Overlap this window's READ with its local partial in the third bank.
  if (first_round)
    reduce_slice<T, Op>(s.partial + processed, s,
        static_cast<size_t>(s.team_rank) * s.nreduce + s.offset + processed,
        count, nullptr);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.drain(peer);
    // CQ completion alone did not make incoming READ bytes stable to the GPU
    // in wire-witness tests. Read the local RX back through the same NIC's
    // self QP before consuming it; the probe result itself is not consumed.
    ops.flush_read_visibility(s.control + Slots::read_flush, s.rx + processed,
                              min(bytes, sizeof(long)));
    ops.hdp(peer);
  }
  acquire_wg();
  T *output = last_round ? dest + s.offset + processed : s.partial + processed;
  merge_staged<T, Op>(output, s.partial + processed,
                      s.rx + processed, count);
}

template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_wg(T *dest, const State<T> &s, const Ops &ops) {
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  const int domain = s.team_rank / s.local_size;
  const int slot = s.team_rank % s.local_size;
  constexpr int window = static_cast<int>(kReadSliceBytes / sizeof(T)) * kReadWindowSlices;
  for (int round = 1; round < s.domains; ++round) {
    int outgoing_domain = domain + round;
    if (outgoing_domain >= s.domains) outgoing_domain -= s.domains;
    int incoming_domain = domain - round;
    if (incoming_domain < 0) incoming_domain += s.domains;
    const int outgoing = outgoing_domain * s.local_size + slot;
    const int incoming = incoming_domain * s.local_size + slot;
    reduce_slice<T, Op>(s.tx, s, static_cast<size_t>(outgoing) * s.nreduce + s.offset,
                        s.count, nullptr);
    publish_wg(ops);
    if (is_thread_zero_in_block()) {
      ops.add(ready_word(s, s.team_rank), 1, s.first_rank + outgoing);
      ops.wait(ready_word(s, incoming), 1);
    }
    for (int processed = 0; processed < s.count;) {
      const int count = min(window, s.count - processed);
      small_read_window_wg<T, Op>(dest, s, processed, count,
          s.first_rank + incoming, round == 1, round == s.domains - 1, ops);
      processed += count;
    }
    // ACK after every lane has consumed RX. Await the outgoing receiver's
    // ACK before overwriting TX for the next round (which has another peer).
    publish_wg(ops);
    if (is_thread_zero_in_block()) {
      ops.add(credit_word(s, s.team_rank), 1, s.first_rank + incoming);
      ops.wait(credit_word(s, outgoing), 1);
      ops.drain(s.first_rank + incoming);
    }
    acquire_wg();
  }
}

// Complete the outgoing payload and its visibility probe before publishing
// ready. The receiver's credit separately protects reuse of its RX bank.
template <typename T, typename Ops>
__device__ __forceinline__ void exchange_ring_slice_wg(
    const State<T> &s, int count, int left, int right, long epoch, const Ops &ops) {
  const int left_pe = s.first_rank + left, right_pe = s.first_rank + right;
  ops.write_nbi_wg(s.rx, s.tx, static_cast<size_t>(count) * sizeof(T), right_pe);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.drain(right_pe);
    // A completed PUT alone did not suffice in the source wire-witness checks.
    ops.read_nbi(s.partial, s.rx, sizeof(long), right_pe);
    ops.drain(right_pe);
    ops.add(ready_word(s, s.team_rank), 1, right_pe);
    ops.wait(ready_word(s, left), epoch);
    ops.hdp(left_pe);
  }
  acquire_wg();
}

// Depth-one ring between matching local slots in every IPC domain. Scratch
// payload capacity is constant with domain count. The last step writes output
// directly; intermediate steps fuse into TX for the next neighbor transfer.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void pipeline_wg(T *dest, const State<T> &s, const Ops &ops) {
  const int slice = static_cast<int>(kSliceBytes / sizeof(T));
  const int domain = s.team_rank / s.local_size;
  const int slot = s.team_rank % s.local_size;
  const int left_domain = domain ? domain - 1 : s.domains - 1;
  const int right_domain = domain + 1 == s.domains ? 0 : domain + 1;
  const int left = left_domain * s.local_size + slot;
  const int right = right_domain * s.local_size + slot;
  const int left_pe = s.first_rank + left;
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  long last_sent = 0;
  for (int processed = 0; processed < s.count;) {
    const int count = min(slice, s.count - processed);
    const int offset = s.offset + processed;
    int target_domain = left_domain;
    for (int step = 0; step < s.domains - 1; ++step) {
      const long epoch = last_sent + 1;
      if (is_thread_zero_in_block() && last_sent)
        ops.wait(credit_word(s, right), last_sent);
      __syncthreads();
      if (step == 0)
        reduce_pipeline_slice<T, Op>(s.tx, s,
            static_cast<size_t>(left) * s.nreduce + offset, count, nullptr);
      publish_wg(ops);
      exchange_ring_slice_wg(s, count, left, right, epoch, ops);
      target_domain = target_domain ? target_domain - 1 : s.domains - 1;
      const int target = target_domain * s.local_size + slot;
      T *output = step == s.domains - 2 ? dest + offset : s.tx;
      reduce_pipeline_slice<T, Op>(output, s,
          static_cast<size_t>(target) * s.nreduce + offset, count, s.rx);
      publish_wg(ops);
      // All RX readers join before the left neighbor can refill this slot.
      if (is_thread_zero_in_block()) ops.add(credit_word(s, s.team_rank), 1, left_pe);
      __syncthreads();
      last_sent = epoch;
    }
    processed += count;
  }
  if (is_thread_zero_in_block()) {
    ops.wait(credit_word(s, right), last_sent);
    ops.drain(left_pe);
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
      ranks < 4 || ranks > ROCSHMEM_BARRIER_SYNC_SIZE || stride != 1) return false;
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  const int local = constmem.ipc_shm_size;
  const int slot = ops.local_slot();
  const bool complete_domains = local > 1 && local <= kMaxLocalRanks &&
      ranks % local == 0 && ranks / local >= 2;
  const int domains = complete_domains ? ranks / local : 0;
  const bool workload_ok = complete_domains &&
      bytes <= SIZE_MAX / static_cast<size_t>(domains - 1);
  const size_t work = workload_ok ? bytes * static_cast<size_t>(domains - 1) : 0;
  bool small = workload_ok && work < kSmallLimit;
  ScratchLayout layout = make_scratch_layout(team->pWrk, bytes, small, ranks);
  if (small && layout.required_bytes > kScratchBytes) {
    small = false;
    layout = make_scratch_layout(team->pWrk, bytes, false, ranks);
  }
  const size_t tiles = bytes / kSliceBytes + (bytes % kSliceBytes != 0);
  const bool epochs_ok = workload_ok &&
      tiles <= static_cast<size_t>(INT64_MAX) / static_cast<size_t>(domains - 1);
  bool supported = constmem.gda_provider == GDAProvider::MLX5 &&
      workload_ok && epochs_ok && slot >= 0 && slot < local &&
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
  const long policy = (static_cast<long>(kReadSliceBytes / 1024) << 8) |
      (static_cast<long>(kSliceBytes / 1024) << 18) |
      (static_cast<long>(kReadWindowSlices) << 28);
  const long vote = supported ? policy | local | (small ? 16 : 32) : -1;
  if (!admit_wg(team, control, vote, ops)) return false;

  const State<T> s = make_state<T>(layout, source, nreduce, offset, count,
                                  first, rank, ranks, local, slot, ops);
  if (small) small_wg<T, Op>(dest, s, ops);
  else pipeline_wg<T, Op>(dest, s, ops);
  publish_wg(ops);
  // No state persists in pWrk. Drain/ACK/join before another collective or
  // the next invocation is allowed to overwrite either payload or control.
  ops.join();
  return true;
}

}  // namespace reduce_scatter_nopxn
}  // namespace rocshmem

#endif  // USE_DAS
